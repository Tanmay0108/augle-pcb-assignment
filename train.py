"""Phase 2: custom CNN, hand-written loss and manual training loop.

As the assignment's file list asks, this file holds the CNN architecture
(``ResBlock``, ``PCBNet``), the training loop with the custom loss
(``focal_bce``), the LR scheduler, early stopping (``EarlyStopping``),
checkpoints (best.pt) and the tracking hooks (metrics.jsonl, TensorBoard).

Run:
    python train.py                 # main model, seed 42 -> runs/main_ap_s42/
    python train.py --seed 43          # another seed -> runs/main_ap_s43/
    python train.py --no-skip          # ablation -> runs/noskip_ap_s42/
    python train.py --overfit 8        # sanity gate: memorise 8 images
    python train.py --epochs 1 --run-name repro_a   # reproducibility check
    python train.py --evaluate         # test set, once -> results/phase2/
    tensorboard --logdir runs          # curves and augmented samples

The model predicts 4 image-level values [IC, CAP, RES, CON] (see
dataset.image_targets): "DINO drew at least 1 box of the class" for IC,
CAP, RES and "DINO drew 4 or more connector boxes" for CON.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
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
import metrics

# ---------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results" / "phase2"
N_TB_IMAGES = 8  # augmented training samples logged per epoch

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
MIN_DELTA = 1e-4  # absolute train-loss drop the scheduler counts as progress
# Model selection (changed after the first run, before any test use, see
# DECISIONS.md): early stopping and best.pt watch the mean val AP of these
# classes; IC is left out (4 val positives, AP at or below the random level
# in every epoch of the first two runs) but still trained, logged, reported.
SELECT_CODES = ("CAP", "RES", "CON")
MIN_AP_GAIN = 0.01  # absolute select_ap gain that counts as "better"
WARMUP_EPOCHS = 5  # epochs 1-5 can never be "best" (early spikes)
CLIP_NORM = 5.0  # gradient-norm safety net (the norm is logged)
NUM_THREADS = 4  # fixed CPU thread count, for identical results per run
CLASS_CODES = ("IC", "CAP", "RES", "CON")  # order of cnn_targets.json
OVERFIT_EPOCHS = 300
OVERFIT_LOSS_FRAC = 0.05  # gate: loss below 5 % of its first value

log = logging.getLogger("train")


@dataclass
class TrainConfig:
    """All settings of one training run (saved in run_config.json)."""

    run_name: str = "main_ap_s42"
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

    ``mode="max"``: improvement means ``value > best + min_delta``;
    ``mode="min"``: ``value < best - min_delta`` (absolute in both).
    Epochs up to ``warmup`` are ignored: they can be neither "best" nor
    "bad". Defaults are the training settings (select_ap, higher is
    better).
    """

    patience: int = ES_PATIENCE
    min_delta: float = MIN_AP_GAIN
    mode: str = "max"
    warmup: int = WARMUP_EPOCHS
    best: float | None = None
    best_epoch: int = 0
    bad_epochs: int = 0

    def improved(self, value: float) -> bool:
        """True if ``value`` beats the best so far by more than min_delta."""
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        """Record one epoch's value; return True if it is a new best."""
        if epoch <= self.warmup:
            return False
        if self.improved(value):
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
    """ReduceLROnPlateau on the train loss (fit() steps it with it): it
    lowers the step size when learning stalls. Absolute threshold."""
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


def checkpoint_info(cfg: TrainConfig, meta: dict, record: dict) -> dict:
    """Settings stored next to the weights (plain types only)."""
    return {
        "run": cfg.run_name,
        "seed": cfg.seed,
        "epoch": record["epoch"],
        "val_loss": record["val_loss"],
        "select_ap": record["select_ap"],
        "widths": list(WIDTHS),
        "skip": cfg.skip,
        "gamma": cfg.gamma,
        "pos_weight": class_weights(meta["train_targets"]).tolist(),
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
            "select_codes": list(SELECT_CODES),
            "min_ap_gain": MIN_AP_GAIN,
            "warmup_epochs": WARMUP_EPOCHS,
            "scheduler_watches": "train_loss",
            "early_stop_watches": "select_ap",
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
    """Tracking hooks: one metrics.jsonl line per epoch (fixed schema) and,
    if enabled, TensorBoard curves and augmented sample images."""

    def __init__(self, out_dir: Path, tensorboard: bool) -> None:
        self.path = out_dir / "metrics.jsonl"
        self.file = self.path.open("w", encoding="utf-8")
        self.writer = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(out_dir))

    def log_epoch(self, record: dict, images: np.ndarray | None) -> None:
        """Append the record to metrics.jsonl; log curves and images."""
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()
        if self.writer is None:
            return
        self.log_scalars(record)
        if images is not None:
            self.writer.add_images(
                "train/augmented_samples_with_boxes",
                images,
                record["epoch"],
                dataformats="NHWC",
            )
        self.writer.flush()

    def log_scalars(self, record: dict) -> None:
        """Loss and per-class metric curves (macro as an extra)."""
        step, w = record["epoch"], self.writer
        w.add_scalar("loss/train", record["train_loss"], step)
        w.add_scalar("loss/val", record["val_loss"], step)
        w.add_scalar("lr", record["lr"], step)
        w.add_scalar("grad_norm", record["grad_norm"], step)
        for key in ("val_f1", "val_ap"):
            for code, value in record[key].items():
                if value is not None:
                    w.add_scalar(f"{key}/{code}", value, step)
        for key in ("val_macro_f1", "val_macro_ap"):
            if record[key] is not None:
                w.add_scalar(f"extra/{key}", record[key], step)

    def close(self) -> None:
        """Close the open files."""
        self.file.close()
        if self.writer is not None:
            self.writer.close()


def sample_images(train_set: Any, n: int = N_TB_IMAGES) -> np.ndarray:
    """The first n training images as augmented in the current epoch
    (the same views the model saw), boxes drawn. Shape (n, H, W, 3)."""
    return np.stack(
        [
            dataset.draw_boxes(*train_set.raw_sample(i))
            for i in range(min(n, len(train_set)))
        ]
    )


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
    val_loss, probs, targets = predict(
        run.model, run.val_loader, run.pos_weight, cfg.gamma, run.device
    )
    summary = metrics.epoch_summary(targets, probs)
    return {
        "schema": 2,
        "run": cfg.run_name,
        "seed": cfg.seed,
        "epoch": epoch,
        "lr": lr,
        "train_loss": train_loss,
        "val_loss": val_loss,
        **summary,
        "select_ap": select_score(summary["val_ap"]),
        "grad_norm": grad_norm,
        "epoch_time_s": round(time.perf_counter() - start, 3),
    }


def select_score(val_ap: dict[str, float | None]) -> float:
    """Model-selection score: mean val AP over SELECT_CODES (IC left out).
    A class without val positives (AP None) is skipped; 0.0 if none."""
    values = [val_ap[c] for c in SELECT_CODES if val_ap[c] is not None]
    return float(np.mean(values)) if values else 0.0


def fit(cfg: TrainConfig) -> list[dict[str, Any]]:
    """Train; the scheduler watches train loss, early stopping and best.pt
    watch select_ap (after the warm-up). Saves last.pt at the end.
    Returns the epoch records (also in metrics.jsonl)."""
    run = setup_run(cfg)
    stopper = EarlyStopping()
    tracker = Tracker(run.out_dir, cfg.tensorboard)
    history = []
    try:
        for epoch in range(1, cfg.epochs + 1):
            record = run_epoch(run, cfg, epoch)
            record["is_best"] = stopper.step(record["select_ap"], epoch)
            if record["is_best"]:
                info = checkpoint_info(cfg, run.meta, record)
                save_checkpoint(run.out_dir / "best.pt", run.model, info)
            run.scheduler.step(record["train_loss"])
            images = sample_images(run.train_set) if cfg.tensorboard else None
            tracker.log_epoch(record, images)
            history.append(record)
            log_progress(record)
            if cfg.early_stopping and stopper.should_stop:
                log.info("early stop: best epoch %d", stopper.best_epoch)
                break
        info = checkpoint_info(cfg, run.meta, history[-1])
        save_checkpoint(run.out_dir / "last.pt", run.model, info)
    finally:
        tracker.close()
    return history


def log_progress(record: dict) -> None:
    """One console/log line per epoch."""
    log.info(
        "epoch %3d  lr %.2e  train %.4f  val %.4f  select_ap %.3f  "
        "grad %.2f  %.1fs%s",
        record["epoch"],
        record["lr"],
        record["train_loss"],
        record["val_loss"],
        record["select_ap"],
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
    model, _ = load_checkpoint(run_dir / "last.pt", pick_device())
    return report_overfit(cfg, model, history)


def report_overfit(cfg: TrainConfig, model: PCBNet, history: list) -> bool:
    """Check and log the overfit-gate result (last checkpoint, val pass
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


# ------------------------------------------------------------ evaluation
EVAL_NOTE = (
    "Scores measure agreement with DINO's labels, not the truth. "
    "Threshold 0.5. The test set was used once. Per-class scores are the "
    "headline; IC has only 3 test positives, so its scores are very noisy. "
    "Always-yes AP = share of positives; Random-order AP = mean AP of "
    "10,000 random orders, the random level for 24 photos (higher)."
)


def eval_sets() -> tuple[Any, Any]:
    """Val and test datasets (no augmentation) with targets."""
    coco = dataset.load_coco(dataset.COCO_PATH)
    splits = json.loads(dataset.SPLITS_PATH.read_text(encoding="utf-8"))
    norm = json.loads(dataset.NORM_PATH.read_text(encoding="utf-8"))
    tcfg = dataset.load_target_config()
    val_set, test_set = (
        dataset.PCBDataset(coco, splits[s], norm, False, target_cfg=tcfg)
        for s in ("val", "test")
    )
    return val_set, test_set


def targets_of(data: Any) -> np.ndarray:
    """Target matrix (N, 4) of a dataset, in its image order."""
    return np.stack([data.image_target[i] for i in data.ids])


def evaluate_run(name: str, val_set: Any, test_set: Any, device) -> dict:
    """Reload runs/<name>/best.pt, check that it reproduces its logged
    val loss and select_ap, and return per-class val and test metrics."""
    model, info = load_checkpoint(RUNS_DIR / name / "best.pt", device)
    pos_weight = torch.tensor(info["pos_weight"], device=device)
    out: dict[str, Any] = {"epoch": info["epoch"]}
    for split, data in (("val", val_set), ("test", test_set)):
        loader = make_loader(data, BATCH_SIZE, False, SEED)
        loss, probs, targets = predict(
            model, loader, pos_weight, info["gamma"], device
        )
        out[split] = metrics.class_metrics(targets, probs)
        out[f"{split}_loss"] = loss
        if split == "val":  # same code path as training (rounded APs)
            summary = metrics.epoch_summary(targets, probs)
            reloaded_select = select_score(summary["val_ap"])
    diffs = (
        abs(out["val_loss"] - info["val_loss"]),
        abs(reloaded_select - info["select_ap"]),
    )
    out["val_loss_logged"] = info["val_loss"]
    out["select_ap_logged"] = info["select_ap"]
    out["reload_check"] = (
        "ok" if max(diffs) < 1e-6 else f"MISMATCH {max(diffs):.2e}"
    )
    return out


def publish(names: list[str]) -> None:
    """Copy the main run's metrics, config and best.pt to results/phase2/
    and the extra seeds' metrics and config to results/phase2/extra/."""
    for f in ("metrics.jsonl", "run_config.json", "best.pt"):
        shutil.copy2(RUNS_DIR / names[0] / f, RESULTS_DIR / f)
    for name in names[1:]:
        target = RESULTS_DIR / "extra" / name
        target.mkdir(parents=True, exist_ok=True)
        for f in ("metrics.jsonl", "run_config.json"):
            shutil.copy2(RUNS_DIR / name / f, target / f)


def evaluate(names: list[str]) -> None:
    """Evaluate the given runs on val and test (test used once): refuses
    if results/phase2/eval_report.json already exists."""
    if (RESULTS_DIR / "eval_report.json").exists():
        log.error("refused: eval_report.json exists (test set used once)")
        sys.exit(1)
    set_seeds(SEED)
    device = pick_device()
    val_set, test_set = eval_sets()
    runs = {n: evaluate_run(n, val_set, test_set, device) for n in names}
    report: dict[str, Any] = {
        "note": EVAL_NOTE,
        "threshold": metrics.THRESHOLD,
        "runs": runs,
        "baseline": {
            "val": metrics.baselines(targets_of(val_set)),
            "test": metrics.baselines(targets_of(test_set)),
        },
    }
    if len(runs) > 1:
        tests = [r["test"] for r in runs.values()]
        report["seed_summary"] = metrics.seed_summary(tests)
    metrics.write_report(report, RESULTS_DIR)
    publish(names)
    for name, r in runs.items():
        log.info(
            "%s: best epoch %d, reload check %s, test loss %.4f",
            name,
            r["epoch"],
            r["reload_check"],
            r["test_loss"],
        )
    log.info("report: %s", RESULTS_DIR / "eval_report.md")


def default_eval_runs() -> list[str]:
    """main_ap_s42 (the main result, fixed in advance), plus main_ap_s43 /
    main_ap_s44 if they were trained (reported only as a range)."""
    extra = [
        f"main_ap_s{s}"
        for s in (43, 44)
        if (RUNS_DIR / f"main_ap_s{s}" / "best.pt").exists()
    ]
    return ["main_ap_s42", *extra]


# --------------------------------------------------------------- figures
def pick_pairs(train_set: Any, n: int = 8) -> list[int]:
    """Sample indices for the before/after figure: 2 horizontal flips,
    1 vertical flip, 1 double flip, 2 strong rotations (>= 12 deg), then
    the samples with the most boxes, in the current epoch."""
    params = [train_set.aug_params(i) for i in range(len(train_set))]

    def first(cond: Any, k: int) -> list[int]:
        return [i for i, p in enumerate(params) if cond(p)][:k]

    picks = (
        first(lambda p: p["hflip"] and not p["vflip"], 2)
        + first(lambda p: p["vflip"] and not p["hflip"], 1)
        + first(lambda p: p["hflip"] and p["vflip"], 1)
        + first(lambda p: abs(p["angle"]) >= 12, 2)
    )
    by_boxes = sorted(
        range(len(train_set)),
        key=lambda i: -len(train_set.targets[train_set.ids[i]][0]),
    )
    return list(dict.fromkeys(picks + by_boxes))[:n]  # no duplicates


def caption(train_set: Any, idx: int, width: int) -> np.ndarray:
    """White 22 px bar with the sample id and its augmentation."""
    import cv2

    p = train_set.aug_params(idx)
    flips = ("H" if p["hflip"] else "") + ("V" if p["vflip"] else "")
    text = (
        f"{train_set.ids[idx]}: rot {p['angle']:+.1f} deg, scale "
        f"{p['scale']:.2f}, shift {p['shift'][0]:+.0f},{p['shift'][1]:+.0f}"
        f" px, flip {flips or '-'}"
    )
    bar = np.full((22, width, 3), 255, dtype=np.uint8)
    cv2.putText(
        bar,
        text,
        (4, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (38, 38, 38),
        1,
        cv2.LINE_AA,
    )
    return bar


def pairs_grid(train_set: Any, epoch: int) -> np.ndarray:
    """Before/after pairs (dataset.before_after) for the picked samples,
    2 per row, with captions and a header line. RGB uint8."""
    import cv2

    train_set.set_epoch(epoch)
    tiles = []
    for idx in pick_pairs(train_set):
        pair = dataset.before_after(train_set, idx)
        tiles.append(np.vstack([caption(train_set, idx, pair.shape[1]), pair]))
    gap = np.full((tiles[0].shape[0], 16, 3), 255, dtype=np.uint8)
    rows = [
        np.hstack([a, gap, b])
        for a, b in zip(tiles[::2], tiles[1::2], strict=True)
    ]
    header = np.full((26, rows[0].shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(
        header,
        f"Left: resized photo, original boxes. Right: "
        f"epoch-{epoch} augmentation, boxes moved with it. "
        "1 IC, 2 CAP, 3 RES, 4 CON",
        (4, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (38, 38, 38),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, *rows])


def make_figures() -> None:
    """results/phase2/curves.png (from metrics.jsonl) and
    augmented_samples.png (before/after pairs at the best epoch)."""
    import cv2

    path = RESULTS_DIR / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    best = [r["epoch"] for r in rows if r["is_best"]][-1]
    val_set, _ = eval_sets()
    y = torch.tensor(targets_of(val_set))
    _, info = load_checkpoint(RESULTS_DIR / "best.pt", torch.device("cpu"))
    w = torch.tensor(info["pos_weight"])
    const = float(focal_bce(torch.zeros_like(y), y, w, info["gamma"]).mean())
    random_ap = metrics.random_order_ap(y.numpy())
    metrics.plot_curves(rows, RESULTS_DIR / "curves.png", random_ap, const)
    train_set, _, _ = build_datasets(TrainConfig(tensorboard=False))
    grid = pairs_grid(train_set, best)
    cv2.imwrite(
        str(RESULTS_DIR / "augmented_samples.png"),
        cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
    )
    log.info("figures written to %s (best epoch %d)", RESULTS_DIR, best)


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
    p.add_argument(
        "--no-early-stop",
        action="store_true",
        help="diagnostic: train all --epochs (best.pt still by val loss)",
    )
    p.add_argument("--evaluate", action="store_true", help="test, once")
    p.add_argument("--runs", nargs="+", default=None, help="for --evaluate")
    p.add_argument("--figures", action="store_true", help="curves + pairs")
    return p.parse_args()


def main() -> None:
    """Train one run, run the overfit gate, or evaluate on test once."""
    args = parse_args()
    if args.figures:
        setup_logging("figures")
        make_figures()
        return
    if args.evaluate:
        setup_logging("evaluate")
        evaluate(args.runs or default_eval_runs())
        return
    if args.overfit:
        setup_logging(f"overfit{args.overfit}")
        sys.exit(0 if overfit_gate(args.overfit) else 1)
    name = args.run_name or (
        f"{'noskip' if args.no_skip else 'main'}_ap_s{args.seed}"
    )
    setup_logging(name)
    cfg = TrainConfig(
        run_name=name,
        seed=args.seed,
        skip=not args.no_skip,
        epochs=args.epochs,
        early_stopping=not args.no_early_stop,
        tensorboard=not args.no_tb,
    )
    log.info("run %s on %s", name, pick_device())
    fit(cfg)


if __name__ == "__main__":
    main()
