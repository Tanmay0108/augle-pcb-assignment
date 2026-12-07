"""Phase 2 helper: classification metrics, always-yes baseline, report.

Pure functions on NumPy arrays (no model inside), so they are tested
without training (tests/test_metrics.py). train.py uses them for the
per-epoch validation metrics and the one-time test evaluation.

Arrays: ``y_true`` (N, C) with 0/1 targets, ``probs`` (N, C) with
probabilities; columns follow CODES. The headline is per class; macro
averages are extras (a class with 3 positives would get 25 % weight).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

CODES = ("IC", "CAP", "RES", "CON")  # order of configs/cnn_targets.json
THRESHOLD = 0.5


# -------------------------------------------------------------- per class
def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """TP, FP, FN, TN for one class (boolean or 0/1 arrays)."""
    t, p = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return {
        "tp": int((t & p).sum()),
        "fp": int((~t & p).sum()),
        "fn": int((t & ~p).sum()),
        "tn": int((~t & ~p).sum()),
    }


def precision_recall_f1(counts: dict) -> tuple[float, float, float]:
    """Precision, recall and F1 from counts; 0.0 where undefined."""
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = precision + recall
    return (
        precision,
        recall,
        (2 * precision * recall / total if total else 0.0),
    )


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Area under the precision-recall curve (threshold-free, from
    scikit-learn); None if the class has no positive example."""
    y_true = np.asarray(y_true) > 0.5
    if not y_true.any():
        return None
    return float(average_precision_score(y_true, scores))


def class_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float = THRESHOLD
) -> dict[str, dict[str, Any]]:
    """Per class: counts, positives, precision, recall, F1 at the
    threshold and AP. Returns {code: {...}}."""
    out = {}
    for c, code in enumerate(CODES):
        counts = confusion_counts(y_true[:, c] > 0.5, probs[:, c] >= threshold)
        precision, recall, f1 = precision_recall_f1(counts)
        out[code] = {
            "positives": counts["tp"] + counts["fn"],
            "images": len(y_true),
            **counts,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap": average_precision(y_true[:, c], probs[:, c]),
        }
    return out


def macro(per_class: dict[str, dict], key: str) -> float | None:
    """Mean of one metric over the classes (an extra, not the headline)."""
    values = [m[key] for m in per_class.values() if m[key] is not None]
    return float(np.mean(values)) if values else None


def epoch_summary(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Validation fields of one metrics.jsonl line."""
    per_class = class_metrics(y_true, probs)
    return {
        "val_f1": {k: round(m["f1"], 4) for k, m in per_class.items()},
        "val_ap": {
            k: None if m["ap"] is None else round(m["ap"], 4)
            for k, m in per_class.items()
        },
        "val_macro_f1": macro(per_class, "f1"),
        "val_macro_ap": macro(per_class, "ap"),
    }


# -------------------------------------------------------------- baseline
def always_yes(y_true: np.ndarray) -> dict[str, dict[str, Any]]:
    """Baseline that says "yes" for every image. With p = share of
    positives: precision p, recall 1, F1 = 2p / (1 + p). A random score
    has AP about p, so p is also the AP baseline."""
    out = {}
    for c, code in enumerate(CODES):
        p = float(np.mean(y_true[:, c] > 0.5))
        out[code] = {
            "positives": int((y_true[:, c] > 0.5).sum()),
            "f1": 2 * p / (1 + p) if p else 0.0,
            "ap": p,
        }
    return out


def seed_summary(per_seed: list[dict[str, dict]]) -> dict[str, dict]:
    """Mean, min and max of F1 and AP over seeds, per class."""
    out = {}
    for code in CODES:
        out[code] = {}
        for key in ("f1", "ap"):
            values = [run[code][key] for run in per_seed]
            values = [v for v in values if v is not None]
            out[code][key] = {
                "mean": float(np.mean(values)) if values else None,
                "min": float(np.min(values)) if values else None,
                "max": float(np.max(values)) if values else None,
            }
    return out


# ---------------------------------------------------------------- report
def fmt(value: float | None) -> str:
    """Two decimals, or '-' for a missing value."""
    return "-" if value is None else f"{value:.2f}"


def markdown_table(per_class: dict, baseline: dict) -> list[str]:
    """Markdown rows: per-class scores next to the always-yes baseline."""
    rows = [
        "| Class | Positives | TP | FP | FN | TN | Precision | Recall | "
        "F1 @0.5 | AP | Always-yes F1 | Always-yes AP |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for code, m in per_class.items():
        b = baseline[code]
        rows.append(
            f"| {code} | {m['positives']} / {m['images']} | {m['tp']} | "
            f"{m['fp']} | {m['fn']} | {m['tn']} | {fmt(m['precision'])} | "
            f"{fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(m['ap'])} | "
            f"{fmt(b['f1'])} | {fmt(b['ap'])} |"
        )
    return rows


def write_report(report: dict[str, Any], out_dir: Path) -> None:
    """Write eval_report.json and eval_report.md (per-class headline,
    macro only as a marked extra)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8"
    )
    lines = ["# Phase 2 evaluation report", "", report["note"], ""]
    for name, run in report["runs"].items():
        for split in ("test", "val"):
            lines += [f"## {name}: {split} (best epoch {run['epoch']})", ""]
            lines += markdown_table(run[split], report["baseline"][split])
            lines += [
                "",
                f"Extra (macro, IC weighs 25 %): F1 "
                f"{fmt(macro(run[split], 'f1'))}, AP "
                f"{fmt(macro(run[split], 'ap'))}.",
                "",
            ]
    if "seed_summary" in report:
        lines += ["## Test over seeds (mean, min-max)", ""]
        for code, m in report["seed_summary"].items():
            f1, ap = m["f1"], m["ap"]
            lines.append(
                f"- {code}: F1 {fmt(f1['mean'])} ({fmt(f1['min'])}-"
                f"{fmt(f1['max'])}), AP {fmt(ap['mean'])} "
                f"({fmt(ap['min'])}-{fmt(ap['max'])})"
            )
    (out_dir / "eval_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
