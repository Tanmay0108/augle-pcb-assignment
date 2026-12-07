"""Deliberately broken COCO files must fail validation (coco_utils)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from coco_utils import validate_coco

VALID: dict[str, Any] = {
    "info": {
        "description": "test",
        "version": "1.0",
        "year": 2026,
        "date_created": "2026-12-07",
    },
    "licenses": [{"id": 1, "name": "CC BY 4.0", "url": ""}],
    "images": [
        {
            "id": 1,
            "file_name": "a.jpg",
            "width": 64,
            "height": 48,
            "license": 1,
        }
    ],
    "categories": [
        {"id": 1, "name": "capacitor", "supercategory": "pcb_component"}
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [10, 10, 20, 10],
            "area": 200,
            "iscrowd": 0,
            "segmentation": [],
        }
    ],
}


def setup(tmp_path: Path, coco: dict, scores: dict | None = None) -> tuple:
    """Write a 64x48 image, the COCO file and the scores file."""
    images = tmp_path / "images"
    images.mkdir(exist_ok=True)
    cv2.imwrite(str(images / "a.jpg"), np.zeros((48, 64, 3), np.uint8))
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(scores or {"1": 0.5}), "utf-8")
    return coco_path, images, scores_path


@pytest.mark.parametrize("full_decode", [True, False])
def test_valid_file_passes_all_layers(
    tmp_path: Path, full_decode: bool
) -> None:
    """The valid file passes schema, logic and pycocotools."""
    coco_path, images, scores = setup(tmp_path, VALID)
    assert (
        validate_coco(coco_path, images, scores, {"a.jpg"}, full_decode) == []
    )


def set_path(coco: dict, path: tuple, value: Any) -> None:
    """Set coco[path...] = value; value None deletes the key."""
    *parents, last = path
    target = coco
    for key in parents:
        target = target[key]
    if value is None:
        del target[last]
    else:
        target[last] = value


BROKEN = [
    ("missing field", ("images", 0, "width"), None, "schema"),
    ("extra field", ("annotations", 0, "score"), 0.9, "schema"),
    ("wrong type", ("annotations", 0, "bbox"), "x", "schema"),
    ("category id 0", ("categories", 0, "id"), 0, "schema"),
    (
        "unknown category",
        ("annotations", 0, "category_id"),
        9,
        "unknown category",
    ),
    ("unknown image", ("annotations", 0, "image_id"), 9, "unknown image"),
    ("unknown license", ("images", 0, "license"), 7, "unknown license"),
    (
        "zero width",
        ("annotations", 0, "bbox"),
        [10, 10, 0, 10],
        "width/height",
    ),
    (
        "outside image",
        ("annotations", 0, "bbox"),
        [50, 10, 20, 10],
        "outside image",
    ),
    ("wrong area", ("annotations", 0, "area"), 999, "area"),
    ("missing file", ("images", 0, "file_name"), "nope.jpg", "cannot read"),
    ("wrong size", ("images", 0, "width"), 65, "JSON says"),
]


@pytest.mark.parametrize(
    ("name", "path", "value", "expected"), BROKEN, ids=[b[0] for b in BROKEN]
)
def test_broken_file_fails(
    tmp_path: Path, name: str, path: tuple, value: Any, expected: str
) -> None:
    """Each single mistake gives at least one matching error."""
    coco = copy.deepcopy(VALID)
    set_path(coco, path, value)
    coco_path, images, scores = setup(tmp_path, coco)
    errors = validate_coco(coco_path, images, scores, None, True)
    assert any(expected in e for e in errors), errors


def test_duplicate_annotation_id_fails(tmp_path: Path) -> None:
    """Two annotations with the same id are reported."""
    coco = copy.deepcopy(VALID)
    coco["annotations"].append(copy.deepcopy(coco["annotations"][0]))
    coco_path, images, scores = setup(tmp_path, coco)
    errors = validate_coco(coco_path, images, scores, None, True)
    assert any("duplicate annotation id" in e for e in errors), errors


def test_unlisted_image_file_fails(tmp_path: Path) -> None:
    """An image on disk that the JSON does not list is reported."""
    coco_path, images, scores = setup(tmp_path, VALID)
    cv2.imwrite(str(images / "b.jpg"), np.zeros((8, 8, 3), np.uint8))
    errors = validate_coco(coco_path, images, scores, None, True)
    assert any("not in the JSON" in e for e in errors), errors


def test_scores_and_sources_mismatch_fail(tmp_path: Path) -> None:
    """Score keys must equal annotation ids; sources must match images."""
    coco_path, images, scores = setup(tmp_path, VALID, {"2": 0.5})
    errors = validate_coco(coco_path, images, scores, {"other.jpg"}, True)
    assert any(e.startswith("scores") for e in errors), errors
    assert any(e.startswith("sources") for e in errors), errors


def test_not_json_fails(tmp_path: Path) -> None:
    """A file that is not JSON at all is reported, not crashed on."""
    coco_path, images, scores = setup(tmp_path, VALID)
    coco_path.write_text("{ not json", encoding="utf-8")
    errors = validate_coco(coco_path, images, scores, None, True)
    assert errors and errors[0].startswith("json")
