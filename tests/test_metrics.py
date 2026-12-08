"""Tests for metrics.py on tiny hand-computed cases."""

import math

import numpy as np

import metrics as m


def test_counts_and_f1():
    """y = 1 1 0 0 1, pred = 1 0 1 0 1: TP 2, FN 1, FP 1, TN 1 -> 2/3."""
    counts = m.confusion_counts(
        np.array([1, 1, 0, 0, 1]), np.array([1, 0, 1, 0, 1])
    )
    assert counts == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    p, r, f1 = m.precision_recall_f1(counts)
    assert math.isclose(p, 2 / 3) and math.isclose(r, 2 / 3)
    assert math.isclose(f1, 2 / 3)


def test_undefined_scores_are_zero():
    """No predicted and no real positives: precision, recall, F1 = 0."""
    counts = m.confusion_counts(np.zeros(4), np.zeros(4))
    assert m.precision_recall_f1(counts) == (0.0, 0.0, 0.0)


def test_average_precision_hand_value():
    """Ranks: TP (P=1, R=.5), FP, TP (P=2/3, R=1): AP = .5*1 + .5*2/3."""
    ap = m.average_precision(
        np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])
    )
    assert math.isclose(ap, 0.5 + 0.5 * 2 / 3, rel_tol=1e-9)


def test_average_precision_without_positives_is_none():
    """AP is undefined for a class with no positive example."""
    assert m.average_precision(np.zeros(3), np.array([0.1, 0.5, 0.9])) is None


def test_always_yes_baseline():
    """p = 0.25 -> F1 = 2p / (1 + p) = 0.4, AP baseline = p; p = 0 -> 0."""
    y = np.zeros((8, 4))
    y[:2, 0] = 1
    base = m.always_yes(y)
    assert math.isclose(base["IC"]["f1"], 0.4)
    assert base["IC"]["ap"] == 0.25 and base["IC"]["positives"] == 2
    assert base["CAP"]["f1"] == 0.0


def test_threshold_is_inclusive_and_macro_skips_none():
    """A probability of exactly 0.5 counts as yes; macro AP ignores a
    class without positives."""
    y = np.array([[1, 0, 1, 0], [0, 0, 1, 1]], dtype=float)
    probs = np.array([[0.5, 0.2, 0.9, 0.1], [0.4, 0.3, 0.8, 0.7]])
    per_class = m.class_metrics(y, probs)
    assert per_class["IC"]["tp"] == 1 and per_class["IC"]["fp"] == 0
    assert per_class["CAP"]["ap"] is None
    assert m.macro(per_class, "ap") is not None


def test_write_report(tmp_path):
    """The report is written as JSON and Markdown with the baseline."""
    y = np.array([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=float)
    per_class = m.class_metrics(y, y * 0.8 + 0.1)
    report = {
        "note": "test note",
        "runs": {"r": {"epoch": 3, "val": per_class, "test": per_class}},
        "baseline": {"val": m.always_yes(y), "test": m.always_yes(y)},
    }
    m.write_report(report, tmp_path)
    text = (tmp_path / "eval_report.md").read_text(encoding="utf-8")
    assert "Always-yes F1" in text and "## r: test (best epoch 3)" in text
    assert (tmp_path / "eval_report.json").exists()


def test_random_order_ap_small_case():
    """1 positive among 2 images: AP is 1 or 0.5, each half the time."""
    y = np.zeros((2, 4))
    y[0, :] = 1
    r = m.random_order_ap(y, n=4000)
    assert all(abs(v - 0.75) < 0.02 for v in r.values())
    assert m.random_order_ap(np.zeros((3, 4)), n=10)["IC"] is None
