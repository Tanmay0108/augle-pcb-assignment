"""Tests for the Phase 3 auditor tools (no LLM needed)."""

import pytest

import auditor_tools as at


def tiny_coco() -> dict:
    """2 images of 1000 x 1000 px; boxes of known sizes."""
    cats = [{"id": 1, "name": "capacitor"}, {"id": 2, "name": "connector"}]
    boxes = [
        (1, 1, 1, [0, 0, 10, 10]),  # area share 0.0001 -> small
        (2, 1, 2, [0, 0, 100, 20]),  # short side 20 px -> small
        (3, 2, 2, [0, 0, 100, 100]),  # 1 % of the image -> not small
        (4, 2, 2, [0, 0, 200, 300]),  # not small
    ]
    anns = [
        {"id": i, "image_id": img, "category_id": c, "bbox": b}
        for i, img, c, b in boxes
    ]
    images = [
        {"id": i, "file_name": f"{i}.jpg", "width": 1000, "height": 1000}
        for i in (1, 2, 3)
    ]
    return {"images": images, "annotations": anns, "categories": cats}


def test_find_small_boxes_rule_and_order():
    """Area share and short-side rules both flag; smallest first."""
    out = at.find_small_boxes(tiny_coco(), scores={"1": 0.3})
    assert out["flagged_boxes"] == 2 and out["flagged_images"] == 1
    assert [b["annotation_id"] for b in out["boxes"]] == [1, 2]
    assert (
        out["boxes"][0]["area_px"] == 100 and out["boxes"][0]["score"] == 0.3
    )
    assert out["flagged_per_class"] == {"capacitor": 1, "connector": 1}


def test_find_small_boxes_custom_threshold_and_limit():
    """A larger area threshold flags more; ``limit`` caps the list."""
    out = at.find_small_boxes(tiny_coco(), max_area_frac=0.02, limit=1)
    assert out["flagged_boxes"] == 3 and len(out["boxes"]) == 1


def test_class_distribution_counts():
    """Boxes, images, shares, empty images and imbalance ratio."""
    out = at.class_distribution(tiny_coco())
    assert out["per_class"]["connector"]["boxes"] == 3
    assert out["per_class"]["capacitor"]["images"] == 1
    assert out["images_without_boxes"] == 1
    assert out["imbalance_ratio"] == 3.0


def test_class_distribution_split_and_unknown_split():
    """A split restricts the images; an unknown split is an error."""
    out = at.class_distribution(tiny_coco(), {"val": [2]}, split="val")
    assert out["total_boxes"] == 2 and out["images"] == 1
    with pytest.raises(ValueError):
        at.class_distribution(tiny_coco(), {"val": [2]}, split="test")


def test_real_annotations_totals():
    """On annotations.json: 1,017 boxes; class counts as in Phase 1."""
    coco = at.load_json(at.COCO_PATH)
    out = at.class_distribution(coco)
    counts = {k: v["boxes"] for k, v in out["per_class"].items()}
    assert out["total_boxes"] == 1017
    assert counts == {
        "integrated circuit": 89,
        "capacitor": 118,
        "resistor": 70,
        "connector": 740,
    }


def test_find_small_boxes_lists_every_flagged_image():
    """All flagged images are returned with counts, even past ``limit``."""
    out = at.find_small_boxes(tiny_coco(), max_area_frac=0.02, limit=1)
    assert out["images"] == [
        {"image_id": 1, "file_name": "1.jpg", "flagged_boxes": 2},
        {"image_id": 2, "file_name": "2.jpg", "flagged_boxes": 1},
    ]
