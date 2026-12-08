"""Phase 3 helper: plain auditor tools over the COCO JSON.

These are the functions the LLM can call (llm_auditor.py describes them
as tools). They read only the COCO dict (annotations.json), the optional
DINO scores and splits, return JSON-serialisable dicts, and are tested
without any LLM (tests/test_auditor_tools.py).

Areas are computed from each box (width x height in pixels of the stored
image), not taken from the COCO "area" field.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
COCO_PATH = ROOT / "annotations.json"
SCORES_PATH = ROOT / "annotation_scores.json"
SPLITS_PATH = ROOT / "splits.json"

# "Suspiciously small" is not defined by the assignment; these defaults are
# our choice (the smallest 1 % of boxes cover about 0.2 % of their image).
SMALL_AREA_FRAC = 0.0025  # box area below 0.25 % of the image area
SMALL_SIDE_PX = 32  # or a short side below 32 px
MAX_LISTED = 10  # boxes listed in a tool answer (keeps the LLM input short)


def load_json(path: Path) -> Any:
    """Read a JSON file (UTF-8)."""
    return json.loads(path.read_text(encoding="utf-8"))


def box_rows(coco: dict, scores: dict | None = None) -> list[dict]:
    """One row per box: ids, class, size, area and area share of its image.

    ``scores`` maps annotation id (as text) to the DINO score, if given.
    """
    images = {img["id"]: img for img in coco["images"]}
    names = {c["id"]: c["name"] for c in coco["categories"]}
    rows = []
    for ann in coco["annotations"]:
        img = images[ann["image_id"]]
        _, _, w, h = ann["bbox"]
        rows.append(
            {
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "file_name": img["file_name"],
                "class": names[ann["category_id"]],
                "width_px": round(w, 1),
                "height_px": round(h, 1),
                "area_px": round(w * h, 1),
                "area_frac": w * h / (img["width"] * img["height"]),
                "score": (scores or {}).get(str(ann["id"])),
            }
        )
    return rows


def is_small_box(
    row: dict,
    max_area_frac: float = SMALL_AREA_FRAC,
    min_side_px: float = SMALL_SIDE_PX,
) -> bool:
    """True if a ``box_rows`` row is below the area share or short side."""
    return (
        row["area_frac"] < max_area_frac
        or min(row["width_px"], row["height_px"]) < min_side_px
    )


def find_small_boxes(
    coco: dict,
    scores: dict | None = None,
    max_area_frac: float = SMALL_AREA_FRAC,
    min_side_px: float = SMALL_SIDE_PX,
    limit: int = MAX_LISTED,
) -> dict[str, Any]:
    """Boxes whose area is below ``max_area_frac`` of the image area or
    whose short side is below ``min_side_px``, smallest first.

    Returns the rule used, the number of flagged boxes and images, counts
    per class, every flagged image with its number of flagged boxes (most
    first; never capped), and up to ``limit`` boxes with their sizes.
    """
    flagged = [
        r
        for r in box_rows(coco, scores)
        if is_small_box(r, max_area_frac, min_side_px)
    ]
    flagged.sort(key=lambda r: r["area_frac"])
    per_image = Counter((r["image_id"], r["file_name"]) for r in flagged)
    for r in flagged:
        r["area_frac"] = round(r["area_frac"], 6)
    return {
        "rule": f"area < {max_area_frac:.4%} of the image or short side "
        f"< {min_side_px} px",
        "total_boxes": len(coco["annotations"]),
        "flagged_boxes": len(flagged),
        "flagged_images": len({r["image_id"] for r in flagged}),
        "flagged_per_class": dict(Counter(r["class"] for r in flagged)),
        "images": [
            {"image_id": i, "file_name": f, "flagged_boxes": n}
            for (i, f), n in per_image.most_common()
        ],
        "boxes": flagged[:limit],
        "listed": min(limit, len(flagged)),
    }


def class_distribution(
    coco: dict, splits: dict | None = None, split: str = "all"
) -> dict[str, Any]:
    """Boxes and images per class, their shares, and the imbalance ratio
    (most / fewest boxes). ``split`` is "all" or a split in splits.json.
    """
    ids = {img["id"] for img in coco["images"]}
    if split != "all":
        if not splits or split not in splits:
            raise ValueError(f"unknown split {split!r}")
        ids = set(splits[split])
    names = {c["id"]: c["name"] for c in coco["categories"]}
    boxes: Counter = Counter()
    images: dict[str, set] = defaultdict(set)
    for ann in coco["annotations"]:
        if ann["image_id"] in ids:
            boxes[names[ann["category_id"]]] += 1
            images[names[ann["category_id"]]].add(ann["image_id"])
    total = sum(boxes.values())
    per_class = {
        name: {
            "boxes": boxes[name],
            "box_share": round(boxes[name] / total, 4) if total else 0.0,
            "images": len(images[name]),
            "image_share": round(len(images[name]) / len(ids), 4),
        }
        for name in names.values()
    }
    counts = [v["boxes"] for v in per_class.values()]
    with_boxes = set().union(*images.values()) if images else set()
    return {
        "split": split,
        "images": len(ids),
        "images_without_boxes": len(ids - with_boxes),
        "total_boxes": total,
        "per_class": per_class,
        "imbalance_ratio": round(max(counts) / min(counts), 2)
        if min(counts)
        else None,
    }
