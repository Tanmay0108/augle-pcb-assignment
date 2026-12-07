"""Phase 2: custom CNN, hand-written loss and manual training loop.

As the assignment's file list asks, this file holds the CNN architecture
(``ResBlock``, ``PCBNet``), the training loop with the custom loss
(``focal_bce``), the LR scheduler, early stopping (``EarlyStopping``),
checkpoints (best.pt) and the tracking hooks (metrics.jsonl, TensorBoard).

Run:
    python train.py                    # main model, seed 42 -> runs/main_s42/
    python train.py --seed 43          # another seed -> runs/main_s43/
    python train.py --no-skip          # ablation -> runs/noskip_s42/
    python train.py --overfit 8        # sanity gate: memorise 8 images
    python train.py --epochs 1 --run-name repro_a   # reproducibility check

The model predicts 4 image-level values [IC, CAP, RES, CON] (see
dataset.image_targets): "DINO drew at least 1 box of the class" for IC,
CAP, RES and "DINO drew 4 or more connector boxes" for CON.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 (standard PyTorch alias)
from torch import nn
from torch.utils.data import DataLoader

import dataset

# ---------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
LOGS_DIR = ROOT / "logs"

SEED = 42
WIDTHS = (16, 16, 32, 64, 128)  # stem width, then the 4 residual blocks
DROPOUT = 0.3
GAMMA = 1.0  # focal exponent
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-2  # AdamW, not applied to BN weights and biases
MAX_EPOCHS = 100
ES_PATIENCE = 10  # early stopping: epochs without improvement
SCHED_PATIENCE = 3  # ReduceLROnPlateau: shorter than ES_PATIENCE
SCHED_FACTOR = 0.5
MIN_LR = 1e-5
MIN_DELTA = 1e-4  # absolute val-loss improvement that counts as "better"
CLIP_NORM = 5.0  # gradient-norm safety net (the norm is logged)
NUM_THREADS = 4  # fixed CPU thread count, for identical results per run
CLASS_CODES = ("IC", "CAP", "RES", "CON")  # order of cnn_targets.json
OVERFIT_EPOCHS = 300
OVERFIT_LOSS_FRAC = 0.05  # gate: loss below 5 % of its first value

log = logging.getLogger("train")


@dataclass
class TrainConfig:
    """All settings of one training run (saved in run_config.json)."""

    run_name: str = "main_s42"
    seed: int = SEED
    skip: bool = True
    epochs: int = MAX_EPOCHS
    batch_size: int = BATCH_SIZE
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    dropout: float = DROPOUT
    gamma: float = GAMMA
    augment: bool = True
    early_stopping: bool = True
    tensorboard: bool = True
    train_ids: list[int] | None = None  # None: train split of splits.json
    val_ids: list[int] | None = None  # None: val split of splits.json
    out_dir: Path | None = None  # None: runs/<run_name>
    extra: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------- model
class ResBlock(nn.Module):
    """conv 3x3 stride 2 -> BN -> ReLU -> conv 3x3 -> BN, plus a skip
    (1x1 conv stride 2 + BN, as the shape changes), add, ReLU.

    With ``skip=False`` the add and the 1x1 projection are left out (the
    no-skip ablation). Input (N, cin, H, W) -> output (N, cout, H/2, W/2).
    """

    def __init__(self, cin: int, cout: int, skip: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.proj = (
            nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=2, bias=False),
                nn.BatchNorm2d(cout),
            )
            if skip
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the block on a batch of feature maps."""
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.proj is not None:
            y = y + self.proj(x)
        return F.relu(y)


class PCBNet(nn.Module):
    """Small CNN from scratch: stem + 4 residual blocks + pooled head.

    3x256x256 image -> 4 logits. Receptive field after stem / blocks:
    3, 15, 39, 87, 183 px. Global average pooling (how much of the image
    shows a part) and global max pooling (is a part there at all) are
    joined before dropout and the linear layer.
    """

    def __init__(
        self,
        widths: tuple[int, ...] = WIDTHS,
        n_out: int = 4,
        skip: bool = True,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                ResBlock(a, b, skip)
                for a, b in zip(widths[:-1], widths[1:], strict=True)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Images (N, 3, H, W) -> logits (N, n_out)."""
        x = self.blocks(self.stem(x))
        pooled = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return self.head(self.dropout(pooled))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ loss
def focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Class-weighted focal binary cross-entropy, per element (N, C).

    BCE = -(w_c * y * log p + (1 - y) * log(1 - p)), with log p and
    log(1 - p) from logsigmoid (stable for large logits). The focal
    factor (1 - p_t)^gamma, p_t = p if y = 1 else 1 - p, lowers the
    weight of easy examples. With gamma = 0 this equals PyTorch's
    BCE-with-logits using ``pos_weight`` (tested).
    """
    log_p = F.logsigmoid(logits)
    log_q = F.logsigmoid(-logits)
    bce = -(pos_weight * targets * log_p + (1 - targets) * log_q)
    p_t = torch.where(targets > 0.5, log_p.exp(), log_q.exp())
    return (1 - p_t).pow(gamma) * bce


def class_weights(targets: np.ndarray) -> torch.Tensor:
    """Positive weight per class = negatives / positives (train split)."""
    pos = targets.sum(axis=0)
    neg = len(targets) - pos
    return torch.tensor(neg / np.maximum(pos, 1), dtype=torch.float32)


# ------------------------------------------------------- early stopping
@dataclass
class EarlyStopping:
    """Stop when the value has not improved for ``patience`` epochs.

    Improvement means ``value < best - min_delta`` (absolute, the same
    rule as the scheduler's ``threshold_mode='abs'``).
    """

    patience: int = ES_PATIENCE
    min_delta: float = MIN_DELTA
    best: float = float("inf")
    best_epoch: int = 0
    bad_epochs: int = 0

    def step(self, value: float, epoch: int) -> bool:
        """Record one epoch's value; return True if it is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        """True once ``patience`` epochs in a row brought no improvement."""
        return self.bad_epochs >= self.patience


# ---------------------------------------------------------------- setup
def set_seeds(seed: int) -> None:
    """Seed Python, NumPy and torch; fix threads; deterministic ops."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(NUM_THREADS)
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device() -> torch.device:
    """GPU if available, else CPU (this project was only run on CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_datasets(cfg: TrainConfig) -> tuple[Any, Any, dict]:
    """Train and val PCBDataset plus the shared metadata (norm stats,
    target config, train targets for the class weights)."""
    coco = dataset.load_coco(dataset.COCO_PATH)
    splits = json.loads(dataset.SPLITS_PATH.read_text(encoding="utf-8"))
    norm = json.loads(dataset.NORM_PATH.read_text(encoding="utf-8"))
    tcfg = dataset.load_target_config()
    train_ids = cfg.train_ids or splits["train"]
    val_ids = cfg.val_ids or splits["val"]
    train_set = dataset.PCBDataset(
        coco, train_ids, norm, cfg.augment, cfg.seed, target_cfg=tcfg
    )
    val_set = dataset.PCBDataset(coco, val_ids, norm, False, target_cfg=tcfg)
    targets = np.stack([train_set.image_target[i] for i in train_ids])
    meta = {"norm": norm, "target_cfg": tcfg, "train_targets": targets}
    return train_set, val_set, meta


def make_loader(data: Any, batch_size: int, train: bool, seed: int):
    """DataLoader: shuffle and drop_last on train only, no workers
    (Windows), seeded shuffling."""
    return DataLoader(
        data,
        batch_size=min(batch_size, len(data)),
        shuffle=train,
        drop_last=train,
        num_workers=0,
        collate_fn=dataset.collate_fn,
        generator=torch.Generator().manual_seed(seed) if train else None,
    )


def make_optimizer(model: nn.Module, cfg: TrainConfig):
    """AdamW; weight decay on conv/linear weights only (not BN/bias)."""
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr)


def make_scheduler(optimizer: torch.optim.Optimizer):
    """ReduceLROnPlateau on val loss, absolute threshold (as EarlyStopping)."""
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHED_FACTOR,
        patience=SCHED_PATIENCE,
        threshold=MIN_DELTA,
        threshold_mode="abs",
        min_lr=MIN_LR,
    )


# ----------------------------------------------------------------- loops
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    pos_weight: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[float, float]:
    """One pass over the training data. Returns (mean loss per sample,
    mean pre-clip gradient norm)."""
    model.train()
    total, count, norms = 0.0, 0, []
    for batch in loader:
        x = batch["images"].to(device)
        y = batch["targets"].to(device)
        optimizer.zero_grad(set_to_none=True)
        per_elem = focal_bce(model(x), y, pos_weight, cfg.gamma)
        per_elem.mean().backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        optimizer.step()
        norms.append(float(norm))
        total += float(per_elem.detach().mean(dim=1).sum())
        count += len(x)
    return total / count, float(np.mean(norms))


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    pos_weight: torch.Tensor,
    gamma: float,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Eval-mode pass. Returns (mean loss per sample, probabilities (N, 4),
    targets (N, 4))."""
    model.eval()
    total, probs, targets = 0.0, [], []
    for batch in loader:
        x = batch["images"].to(device)
        y = batch["targets"].to(device)
        logits = model(x)
        loss = focal_bce(logits, y, pos_weight, gamma).mean(dim=1)
        total += float(loss.sum())
        probs.append(torch.sigmoid(logits).cpu().numpy())
        targets.append(y.cpu().numpy())
    y_all = np.concatenate(targets)
    return total / len(y_all), np.concatenate(probs), y_all


# ----------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, model: nn.Module, info: dict) -> None:
    """Save weights plus the settings needed to rebuild the model."""
    torch.save({"state_dict": model.state_dict(), "info": info}, path)


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[PCBNet, dict[str, Any]]:
    """Rebuild a PCBNet from best.pt; returns (model in eval mode, info)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    info = ckpt["info"]
    model = PCBNet(tuple(info["widths"]), skip=info["skip"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, info


def checkpoint_info(cfg: TrainConfig, meta: dict, epoch: int, val: float):
    """Settings stored next to the weights (plain types only)."""
    return {
        "run": cfg.run_name,
        "seed": cfg.seed,
        "epoch": epoch,
        "val_loss": val,
        "widths": list(WIDTHS),
        "skip": cfg.skip,
        "classes": meta["target_cfg"]["classes"],
        "connector_min_boxes": meta["target_cfg"]["connector_min_boxes"],
        "norm_mean": meta["norm"]["mean"],
        "norm_std": meta["norm"]["std"],
    }


# -------------------------------------------------------------- tracking
def run_config(cfg: TrainConfig, model, pos_weight, device, n_ids) -> dict:
    """Everything needed to repeat the run, for run_config.json."""
    import cv2

    settings = {k: v for k, v in asdict(cfg).items() if k[-4:] != "_ids"}
    settings["out_dir"] = str(cfg.out_dir) if cfg.out_dir else None
    return {
        "settings": settings,
        "images": n_ids,
        "parameters": count_parameters(model),
        "pos_weight": dict(zip(CLASS_CODES, pos_weight.tolist(), strict=True)),
        "constants": {
            "widths": list(WIDTHS),
            "es_patience": ES_PATIENCE,
            "sched_patience": SCHED_PATIENCE,
            "sched_factor": SCHED_FACTOR,
            "min_lr": MIN_LR,
            "min_delta": MIN_DELTA,
            "clip_norm": CLIP_NORM,
            "num_threads": NUM_THREADS,
        },
        "device": str(device),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
    }


class Tracker:
    """Tracking hooks: one metrics.jsonl line per epoch (fixed schema)."""

    def __init__(self, out_dir: Path) -> None:
        self.path = out_dir / "metrics.jsonl"
        self.file = self.path.open("w", encoding="utf-8")

    def log_epoch(self, record: dict) -> None:
        """Append one epoch record to metrics.jsonl and flush it."""
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def close(self) -> None:
        """Close the open files."""
        self.file.close()


# ------------------------------------------------------------- training
@dataclass
class Run:
    """The objects of one training run, built by ``setup_run``."""

    model: PCBNet
    optimizer: torch.optim.Optimizer
    scheduler: Any
    train_set: Any
    train_loader: DataLoader
    val_loader: DataLoader
    pos_weight: torch.Tensor
    device: torch.device
    out_dir: Path
    meta: dict


def setup_run(cfg: TrainConfig) -> Run:
    """Seed everything, build data, model, optimizer and scheduler, and
    write run_config.json."""
    set_seeds(cfg.seed)
    device = pick_device()
    out_dir = cfg.out_dir or RUNS_DIR / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_set, val_set, meta = build_datasets(cfg)
    pos_weight = class_weights(meta["train_targets"])
    model = PCBNet(skip=cfg.skip, dropout=cfg.dropout).to(device)
    optimizer = make_optimizer(model, cfg)
    n_ids = {"train": len(train_set), "val": len(val_set)}
    config = run_config(cfg, model, pos_weight, device, n_ids)
    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=1), encoding="utf-8"
    )
    return Run(
        model=model,
        optimizer=optimizer,
        scheduler=make_scheduler(optimizer),
        train_set=train_set,
        train_loader=make_loader(train_set, cfg.batch_size, True, cfg.seed),
        val_loader=make_loader(val_set, cfg.batch_size, False, cfg.seed),
        pos_weight=pos_weight.to(device),
        device=device,
        out_dir=out_dir,
        meta=meta,
    )


def run_epoch(run: Run, cfg: TrainConfig, epoch: int) -> dict[str, Any]:
    """Train one epoch, validate, and return the metrics.jsonl record."""
    start = time.perf_counter()
    run.train_set.set_epoch(epoch)
    lr = run.optimizer.param_groups[0]["lr"]
    train_loss, grad_norm = train_one_epoch(
        run.model,
        run.train_loader,
        run.optimizer,
        run.pos_weight,
        cfg,
        run.device,
    )
    val_loss, _, _ = predict(
        run.model, run.val_loader, run.pos_weight, cfg.gamma, run.device
    )
    return {
        "schema": 1,
        "run": cfg.run_name,
        "seed": cfg.seed,
        "epoch": epoch,
        "lr": lr,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "grad_norm": grad_norm,
        "epoch_time_s": round(time.perf_counter() - start, 3),
    }


def fit(cfg: TrainConfig) -> list[dict[str, Any]]:
    """Train with LR scheduling and early stopping; save best.pt by val
    loss. Returns the list of epoch records (also in metrics.jsonl)."""
    run = setup_run(cfg)
    stopper = EarlyStopping()
    tracker = Tracker(run.out_dir)
    history = []
    try:
        for epoch in range(1, cfg.epochs + 1):
            record = run_epoch(run, cfg, epoch)
            record["is_best"] = stopper.step(record["val_loss"], epoch)
            if record["is_best"]:
                info = checkpoint_info(
                    cfg, run.meta, epoch, record["val_loss"]
                )
                save_checkpoint(run.out_dir / "best.pt", run.model, info)
            run.scheduler.step(record["val_loss"])
            tracker.log_epoch(record)
            history.append(record)
            log_progress(record)
            if cfg.early_stopping and stopper.should_stop:
                log.info("early stop: best epoch %d", stopper.best_epoch)
                break
    finally:
        tracker.close()
    return history


def log_progress(record: dict) -> None:
    """One console/log line per epoch."""
    log.info(
        "epoch %3d  lr %.2e  train %.4f  val %.4f  grad %.2f  %.1fs%s",
        record["epoch"],
        record["lr"],
        record["train_loss"],
        record["val_loss"],
        record["grad_norm"],
        record["epoch_time_s"],
        "  *best" if record["is_best"] else "",
    )


# ----------------------------------------------------------- sanity gate
def overfit_gate(n: int) -> bool:
    """Train on n training images (no augmentation, dropout or weight
    decay) and check the model can memorise them: all labels right at
    0.5 and the loss below OVERFIT_LOSS_FRAC of its first value."""
    splits = json.loads(dataset.SPLITS_PATH.read_text(encoding="utf-8"))
    ids = splits["train"][:n]
    cfg = TrainConfig(
        run_name=f"overfit{n}",
        epochs=OVERFIT_EPOCHS,
        dropout=0.0,
        weight_decay=0.0,
        augment=False,
        early_stopping=False,
        tensorboard=False,
        train_ids=ids,
        val_ids=ids,
    )
    history = fit(cfg)
    run_dir = RUNS_DIR / cfg.run_name
    model, _ = load_checkpoint(run_dir / "best.pt", pick_device())
    return report_overfit(cfg, model, history)


def report_overfit(cfg: TrainConfig, model: PCBNet, history: list) -> bool:
    """Check and log the overfit-gate result (best checkpoint, val pass
    over the same images without augmentation)."""
    train_set, val_set, meta = build_datasets(cfg)
    loader = make_loader(val_set, cfg.batch_size, False, cfg.seed)
    pos_weight = class_weights(meta["train_targets"])
    loss, probs, targets = predict(
        model, loader, pos_weight, cfg.gamma, pick_device()
    )
    right = int(((probs >= 0.5) == (targets > 0.5)).sum())
    first = history[0]["val_loss"]
    passed = right == targets.size and loss < OVERFIT_LOSS_FRAC * first
    log.info(
        "OVERFIT GATE %s: %d/%d labels right, loss %.5f (first %.5f, "
        "limit %.5f)",
        "PASS" if passed else "FAIL",
        right,
        targets.size,
        loss,
        first,
        OVERFIT_LOSS_FRAC * first,
    )
    return passed


# ----------------------------------------------------------------- main
def setup_logging(run_name: str) -> None:
    """Log to the console and to logs/train_<run_name>.log."""
    LOGS_DIR.mkdir(exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    path = LOGS_DIR / f"train_{run_name}.log"
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(path, mode="w", encoding="utf-8"),
    ):
        handler.setFormatter(fmt)
        log.addHandler(handler)


def parse_args() -> argparse.Namespace:
    """Command-line options (see the module docstring)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no-skip", action="store_true", help="ablation")
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--run-name", default=None)
    p.add_argument("--overfit", type=int, default=0, metavar="N")
    p.add_argument("--no-tb", action="store_true", help="no TensorBoard")
    return p.parse_args()


def main() -> None:
    """Train one run, or run the overfit gate."""
    args = parse_args()
    if args.overfit:
        setup_logging(f"overfit{args.overfit}")
        sys.exit(0 if overfit_gate(args.overfit) else 1)
    name = args.run_name or (
        f"{'noskip' if args.no_skip else 'main'}_s{args.seed}"
    )
    setup_logging(name)
    cfg = TrainConfig(
        run_name=name,
        seed=args.seed,
        skip=not args.no_skip,
        epochs=args.epochs,
        tensorboard=not args.no_tb,
    )
    log.info("run %s on %s", name, pick_device())
    fit(cfg)


if __name__ == "__main__":
    main()
