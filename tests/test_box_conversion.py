"""DINO box -> COCO box conversion, checked by hand on a landscape and a
portrait image. Catches swapped width/height and xyxy vs xywh mistakes.
"""

from __future__ import annotations

import numpy as np

from coco_utils import check_box
from collect_and_annotate import build_coco, dino_box_to_coco


def one_image(width: int, height: int, box: list[float]) -> dict:
    """COCO dict for one image with one DINO box (via build_coco)."""
    row = {
        "image_id": "7",
        "file_name": "x.jpg",
        "stored_w": str(width),
        "stored_h": str(height),
        "licence": "CC0",
        "licence_url": "",
    }
    finals = {"7": [{"cls": "capacitor", "score": 0.5, "box": np.array(box)}]}
    coco, scores = build_coco([row], finals)
    assert scores == {"1": 0.5}
    return coco


def test_landscape_hand_computed() -> None:
    """1600x1200: [100.5, 200.25, 400.75, 260] -> [100.5, 200.25,
    300.25, 59.75]."""
    assert dino_box_to_coco([100.5, 200.25, 400.75, 260.0]) == [
        100.5,
        200.25,
        300.25,
        59.75,
    ]
    coco = one_image(1600, 1200, [100.5, 200.25, 400.75, 260.0])
    img, ann = coco["images"][0], coco["annotations"][0]
    assert (img["width"], img["height"]) == (1600, 1200)
    assert ann["bbox"] == [100.5, 200.25, 300.25, 59.75]
    assert ann["area"] == round(300.25 * 59.75, 2)
    assert check_box(ann, img) == []


def test_portrait_hand_computed() -> None:
    """1140x1600: a box low in the image only fits if height is 1600."""
    box = [50.0, 1400.0, 1100.0, 1590.0]
    coco = one_image(1140, 1600, box)
    img, ann = coco["images"][0], coco["annotations"][0]
    assert (img["width"], img["height"]) == (1140, 1600)
    assert ann["bbox"] == [50.0, 1400.0, 1050.0, 190.0]
    assert ann["area"] == 199500.0
    assert check_box(ann, img) == []
    swapped = {**img, "width": 1600, "height": 1140}
    assert check_box(ann, swapped), "a swapped size must be caught"
