"""COCO JSON validation in three layers, shared by collect_and_annotate.py
and dataset.py.

Layer 1: a strict jsonschema we wrote (required fields, types, no extras).
Layer 2: logic checks (ids, references, box geometry, files and sizes).
Layer 3: pycocotools loads the file and builds its index.
Every check returns a list of error strings; an empty list means valid.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

import cv2
from jsonschema import Draft202012Validator
from PIL import Image

AREA_TOL = 0.5  # px^2: allowed |area - w*h| (rounding to 2 decimals)
EDGE_TOL = 0.01  # px: allowed overshoot of a box past the image edge
MAX_ERRORS_SHOWN = 20

_INT = {"type": "integer"}
_STR = {"type": "string"}


def _strict(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """Object schema that lists its fields and forbids any others."""
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


COCO_SCHEMA: dict[str, Any] = _strict(
    {
        "info": _strict(
            {
                "description": _STR,
                "version": _STR,
                "year": _INT,
                "contributor": _STR,
                "url": _STR,
                "date_created": _STR,
            },
            ["description", "version", "year", "date_created"],
        ),
        "licenses": {
            "type": "array",
            "items": _strict(
                {"id": _INT, "name": _STR, "url": _STR},
                ["id", "name", "url"],
            ),
        },
        "images": {
            "type": "array",
            "minItems": 1,
            "items": _strict(
                {
                    "id": _INT,
                    "file_name": _STR,
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "license": _INT,
                    "date_captured": _STR,
                },
                ["id", "file_name", "width", "height", "license"],
            ),
        },
        "categories": {
            "type": "array",
            "minItems": 1,
            "items": _strict(
                {
                    "id": {"type": "integer", "minimum": 1},
                    "name": _STR,
                    "supercategory": _STR,
                },
                ["id", "name", "supercategory"],
            ),
        },
        "annotations": {
            "type": "array",
            "items": _strict(
                {
                    "id": _INT,
                    "image_id": _INT,
                    "category_id": {"type": "integer", "minimum": 1},
                    "bbox": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "area": {"type": "number", "minimum": 0},
                    "iscrowd": {"enum": [0, 1]},
                    "segmentation": {"type": "array"},
                },
                [
                    "id",
                    "image_id",
                    "category_id",
                    "bbox",
                    "area",
                    "iscrowd",
                    "segmentation",
                ],
            ),
        },
    },
    ["info", "licenses", "images", "annotations", "categories"],
)


# ------------------------------------------------------------- layer 1
def check_schema(coco: dict[str, Any]) -> list[str]:
    """Layer 1: validate against COCO_SCHEMA. Returns error messages."""
    validator = Draft202012Validator(COCO_SCHEMA)
    return [
        f"schema: {'/'.join(map(str, e.absolute_path))}: {e.message}"
        for e in validator.iter_errors(coco)
    ]


# ------------------------------------------------------------- layer 2
def duplicate_ids(items: list[dict[str, Any]], kind: str) -> list[str]:
    """Errors for ids that appear more than once in a COCO list."""
    seen: set[int] = set()
    errors = []
    for item in items:
        if item["id"] in seen:
            errors.append(f"logic: duplicate {kind} id {item['id']}")
        seen.add(item["id"])
    return errors


def check_box(ann: dict[str, Any], img: dict[str, Any]) -> list[str]:
    """Errors for one annotation box: size, inside image, area."""
    x, y, w, h = ann["bbox"]
    tag = f"logic: annotation {ann['id']}"
    errors = []
    if w <= 0 or h <= 0:
        errors.append(f"{tag}: width/height must be > 0")
    if (
        x < -EDGE_TOL
        or y < -EDGE_TOL
        or x + w > img["width"] + EDGE_TOL
        or y + h > img["height"] + EDGE_TOL
    ):
        errors.append(f"{tag}: box outside image {img['id']}")
    if abs(ann["area"] - w * h) > AREA_TOL:
        errors.append(f"{tag}: area {ann['area']} != w*h {w * h:.2f}")
    return errors


def check_references(coco: dict[str, Any]) -> list[str]:
    """Errors for unique ids, dangling image/category ids and boxes."""
    errors = []
    for key, kind in [
        ("images", "image"),
        ("annotations", "annotation"),
        ("categories", "category"),
        ("licenses", "license"),
    ]:
        errors += duplicate_ids(coco[key], kind)
    images = {i["id"]: i for i in coco["images"]}
    cat_ids = {c["id"] for c in coco["categories"]}
    lic_ids = {lic["id"] for lic in coco["licenses"]}
    errors += [
        f"logic: image {i['id']} has unknown license {i['license']}"
        for i in coco["images"]
        if i["license"] not in lic_ids
    ]
    for ann in coco["annotations"]:
        if ann["category_id"] not in cat_ids:
            errors.append(
                f"logic: annotation {ann['id']}: unknown "
                f"category {ann['category_id']}"
            )
        if ann["image_id"] not in images:
            errors.append(
                f"logic: annotation {ann['id']}: unknown "
                f"image {ann['image_id']}"
            )
        else:
            errors += check_box(ann, images[ann["image_id"]])
    return errors


def image_size(path: Path, full_decode: bool) -> tuple[int, int] | None:
    """(width, height) of an image file, or None if it cannot be read.

    full_decode=True decodes all pixels with OpenCV (slow, thorough);
    False reads only the file header with Pillow (fast).
    """
    if full_decode:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return None if img is None else (img.shape[1], img.shape[0])
    try:
        with Image.open(path) as im:
            return im.size
    except OSError:
        return None


def check_files(
    coco: dict[str, Any], images_dir: Path, full_decode: bool
) -> list[str]:
    """Errors for missing files, size mismatches and unlisted files."""
    errors = []
    for img in coco["images"]:
        size = image_size(images_dir / img["file_name"], full_decode)
        if size is None:
            errors.append(f"files: cannot read {img['file_name']}")
        elif size != (img["width"], img["height"]):
            errors.append(
                f"files: {img['file_name']} is {size}, JSON says "
                f"{(img['width'], img['height'])}"
            )
    listed = {i["file_name"] for i in coco["images"]}
    on_disk = {p.name for p in images_dir.glob("*.jpg")}
    errors += [
        f"files: {n} is in {images_dir.name}/ but not in the JSON"
        for n in sorted(on_disk - listed)
    ]
    return errors


def check_scores(coco: dict[str, Any], scores: dict[str, float]) -> list[str]:
    """Errors if annotation_scores.json keys != the annotation ids."""
    ann_ids = {str(a["id"]) for a in coco["annotations"]}
    if set(scores) == ann_ids:
        return []
    return [
        f"scores: {len(set(scores) ^ ann_ids)} ids differ between "
        "annotation_scores.json and annotations.json"
    ]


def check_sources(coco: dict[str, Any], source_files: set[str]) -> list[str]:
    """Errors if sources.csv file names != the COCO image file names."""
    listed = {i["file_name"] for i in coco["images"]}
    if listed == source_files:
        return []
    return [
        f"sources: {len(listed ^ source_files)} file names differ "
        "between sources.csv and annotations.json"
    ]


# ------------------------------------------------------------- layer 3
def check_pycocotools(path: Path) -> list[str]:
    """Layer 3: load the file with pycocotools (its prints are hidden)."""
    from pycocotools.coco import COCO

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            COCO(str(path))
    except Exception as exc:  # pycocotools raises plain exceptions
        return [f"pycocotools: {type(exc).__name__}: {exc}"]
    return []


# ------------------------------------------------------------- all layers
def validate_coco(
    coco_path: Path,
    images_dir: Path,
    scores_path: Path | None = None,
    source_files: set[str] | None = None,
    full_decode: bool = True,
) -> list[str]:
    """Run all three layers on one COCO file. Returns all errors.

    Layer 2 runs only if layer 1 passes (it relies on the field types).
    """
    try:
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"json: cannot load {coco_path.name}: {exc}"]
    errors = check_schema(coco)
    if errors:
        return errors
    errors = check_references(coco)
    errors += check_files(coco, images_dir, full_decode)
    if scores_path is not None:
        errors += check_scores(
            coco, json.loads(scores_path.read_text(encoding="utf-8"))
        )
    if source_files is not None:
        errors += check_sources(coco, source_files)
    return errors + check_pycocotools(coco_path)


def print_report(errors: list[str]) -> None:
    """Print a short validation report (first MAX_ERRORS_SHOWN errors)."""
    if not errors:
        print("COCO validation: PASSED (schema, logic, pycocotools)")
        return
    print(f"COCO validation: FAILED with {len(errors)} errors")
    for err in errors[:MAX_ERRORS_SHOWN]:
        print("  -", err)
