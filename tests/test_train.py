"""Tests for train.py: model size, loss, early stopping, checkpoints,
gradients and same-seed reproducibility."""

import json
import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import dataset
import train as t


# ----------------------------------------------------------------- model
def test_parameter_counts():
    """Counts match the layer table in docs/phase2_plan.md."""
    assert t.count_parameters(t.PCBNet()) == 308_852
    assert t.count_parameters(t.PCBNet(skip=False)) == 297_364


def test_output_shape():
    """A batch of 2 images gives 2 x 4 logits."""
    model = t.PCBNet().eval()
    assert tuple(model(torch.zeros(2, 3, 256, 256)).shape) == (2, 4)


# ------------------------------------------------------------------ loss
def random_case(seed: int = 0):
    """Logits, 0/1 targets and positive weights for 6 samples x 4 classes."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(6, 4, generator=g) * 3
    targets = (torch.rand(6, 4, generator=g) > 0.5).float()
    weights = torch.tensor([2.74, 1.27, 2.63, 0.97])
    return logits, targets, weights


def test_focal_gamma0_equals_bce():
    """gamma = 0 and weight 1 is plain BCE-with-logits."""
    z, y, _ = random_case()
    ours = t.focal_bce(z, y, torch.ones(4), gamma=0.0).mean()
    ref = F.binary_cross_entropy_with_logits(z, y)
    assert torch.allclose(ours, ref, atol=1e-6)


def test_focal_gamma0_equals_bce_pos_weight():
    """gamma = 0 with class weights is BCE-with-logits with pos_weight."""
    z, y, w = random_case(1)
    ours = t.focal_bce(z, y, w, gamma=0.0).mean()
    ref = F.binary_cross_entropy_with_logits(z, y, pos_weight=w)
    assert torch.allclose(ours, ref, atol=1e-6)


def test_focal_hand_value():
    """z = 0, y = 1, gamma = 2: p = 0.5, so loss = 0.25 * ln 2."""
    loss = t.focal_bce(torch.zeros(1, 1), torch.ones(1, 1), torch.ones(1), 2)
    assert math.isclose(float(loss), 0.25 * math.log(2), rel_tol=1e-6)


def test_focal_never_above_bce():
    """The focal factor is <= 1, so focal <= weighted BCE everywhere."""
    z, y, w = random_case(2)
    focal = t.focal_bce(z, y, w, gamma=1.0)
    bce = t.focal_bce(z, y, w, gamma=0.0)
    assert bool((focal <= bce + 1e-7).all())


def test_focal_extreme_logits_finite():
    """Logits of +-50 give finite loss and finite gradients."""
    z = torch.tensor([[50.0, -50.0, 50.0, -50.0]], requires_grad=True)
    y = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    loss = t.focal_bce(z, y, torch.full((4,), 2.0), gamma=1.0).mean()
    loss.backward()
    assert math.isfinite(float(loss.detach()))
    assert bool(torch.isfinite(z.grad).all())


# ------------------------------------------------------- early stopping
def test_early_stopping_sequence():
    """Best at epoch 4, then 10 worse epochs: stop after epoch 14."""
    values = [1.0, 0.8, 0.85, 0.79] + [0.8 + i / 100 for i in range(10)]
    es = t.EarlyStopping(patience=10, min_delta=1e-4, mode="min", warmup=0)
    stopped_at = None
    for epoch, v in enumerate(values, start=1):
        es.step(v, epoch)
        if es.should_stop:
            stopped_at = epoch
            break
    assert es.best_epoch == 4
    assert stopped_at == 14


def test_early_stopping_min_delta():
    """A change smaller than min_delta does not count as better."""
    es = t.EarlyStopping(patience=10, min_delta=1e-4, mode="min", warmup=0)
    assert es.step(0.5, 1)
    assert not es.step(0.49995, 2)
    assert es.step(0.4998, 3)


def test_early_stopping_max_mode_with_warmup():
    """Training settings: higher select_ap is better, gains under 0.01 do
    not count, and epochs 1-5 are ignored (the epoch-3 spike)."""
    values = [0.30, 0.40, 0.90, 0.40, 0.40, 0.41, 0.415, 0.43]
    es = t.EarlyStopping()
    best = [es.step(v, e) for e, v in enumerate(values, start=1)]
    assert best == [False] * 5 + [True, False, True]
    assert es.best_epoch == 8 and es.bad_epochs == 0


def test_select_score_leaves_out_ic():
    """select_ap = mean val AP of CAP, RES, CON; IC and missing APs are
    ignored."""
    val_ap = {"IC": 1.0, "CAP": 0.3, "RES": 0.6, "CON": None}
    assert abs(t.select_score(val_ap) - 0.45) < 1e-12


def test_scheduler_halves_lr_when_train_loss_is_flat():
    """ReduceLROnPlateau (patience 3): the first value is the reference;
    the LR is halved at the 4th epoch without improvement, not before."""
    opt = torch.optim.AdamW(t.PCBNet().parameters(), lr=1e-3)
    sched = t.make_scheduler(opt)
    for _ in range(4):
        sched.step(0.5)
    assert opt.param_groups[0]["lr"] == 1e-3
    sched.step(0.5)
    assert opt.param_groups[0]["lr"] == 5e-4


# ----------------------------------------------------------- checkpoints
def test_checkpoint_reload_identical(tmp_path):
    """best.pt reloads into a fresh model with identical outputs."""
    torch.manual_seed(0)
    model = t.PCBNet().eval()
    info = {"widths": list(t.WIDTHS), "skip": True}
    t.save_checkpoint(tmp_path / "best.pt", model, info)
    loaded, _ = t.load_checkpoint(tmp_path / "best.pt", torch.device("cpu"))
    x = torch.randn(3, 3, 256, 256)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))


# ------------------------------------------------------------- gradients
@pytest.mark.parametrize("skip", [True, False])
def test_every_parameter_gets_a_gradient(skip):
    """Train mode, batch of 16: every parameter tensor has a finite,
    non-zero gradient norm after one backward step."""
    torch.manual_seed(0)
    model = t.PCBNet(skip=skip).train()
    x = torch.randn(16, 3, 256, 256)
    y = (torch.rand(16, 4) > 0.5).float()
    t.focal_bce(model(x), y, torch.ones(4), t.GAMMA).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        norm = float(p.grad.norm())
        assert math.isfinite(norm) and norm > 0, f"{name}: {norm}"


# ------------------------------------------------------- reproducibility
def first_epoch_loss(tmp_path, tag: str) -> float:
    """Train 1 epoch on 8 real training images; return the train loss."""
    splits = json.loads(dataset.SPLITS_PATH.read_text(encoding="utf-8"))
    cfg = t.TrainConfig(
        run_name=tag,
        epochs=1,
        batch_size=4,
        tensorboard=False,
        train_ids=splits["train"][:8],
        val_ids=splits["val"][:4],
        out_dir=tmp_path / tag,
    )
    return t.fit(cfg)[0]["train_loss"]


def test_same_seed_same_first_epoch_loss(tmp_path):
    """Two runs with the same seed give exactly the same first-epoch loss."""
    assert first_epoch_loss(tmp_path, "a") == first_epoch_loss(tmp_path, "b")


SCHEMA_KEYS = {
    "schema", "run", "seed", "epoch", "lr", "train_loss", "val_loss",
    "val_f1", "val_ap", "val_macro_f1", "val_macro_ap", "select_ap",
    "grad_norm",
    "is_best", "epoch_time_s",
}  # fmt: skip


def test_metrics_jsonl_schema_and_tensorboard(tmp_path):
    """One epoch writes one metrics.jsonl line with the fixed schema
    (Phase 3 reads it), a TensorBoard event file and last.pt."""
    splits = json.loads(dataset.SPLITS_PATH.read_text(encoding="utf-8"))
    cfg = t.TrainConfig(
        run_name="schema",
        epochs=1,
        batch_size=4,
        train_ids=splits["train"][:8],
        val_ids=splits["val"][:4],
        out_dir=tmp_path,
    )
    t.fit(cfg)
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    record = json.loads(lines[0])
    assert len(lines) == 1 and set(record) == SCHEMA_KEYS
    assert record["schema"] == 2 and record["is_best"] is False
    assert set(record["val_f1"]) == {"IC", "CAP", "RES", "CON"}
    assert list(tmp_path.glob("events.out.tfevents.*"))
    assert (tmp_path / "last.pt").exists()  # no best.pt in the warm-up
