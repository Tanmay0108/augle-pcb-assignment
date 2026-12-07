"""Tests for the Phase 2 CNN targets and the image cache in dataset.py."""

import json

import numpy as np
import pytest

import dataset as d

CONFIG = {
    "classes": ["integrated circuit", "capacitor", "resistor", "connector"],
    "presence_classes": ["integrated circuit", "capacitor", "resistor"],
    "connector_min_boxes": 4,
}


def tiny_coco(con_boxes: dict[int, int], ic_images: set[int]) -> dict:
    """COCO dict: image i gets con_boxes[i] connector boxes, plus one IC
    box if i is in ic_images."""
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CONFIG["classes"])]
    anns = []
    for image_id, n in con_boxes.items():
        anns += [{"image_id": image_id, "category_id": 4}] * n
        if image_id in ic_images:
            anns.append({"image_id": image_id, "category_id": 1})
    images = [{"id": i} for i in con_boxes]
    return {"images": images, "annotations": anns, "categories": cats}


def test_connector_threshold_edge():
    """3 connector boxes -> CON 0; 4 boxes -> CON 1."""
    t = d.image_targets(tiny_coco({1: 3, 2: 4}, set()), CONFIG)
    assert t[1].tolist() == [0, 0, 0, 0]
    assert t[2].tolist() == [0, 0, 0, 1]


def test_presence_and_empty_image():
    """One IC box is enough for IC = 1; an image without boxes is all 0."""
    t = d.image_targets(tiny_coco({1: 0, 2: 5}, {2}), CONFIG)
    assert t[1].tolist() == [0, 0, 0, 0]
    assert t[2].tolist() == [1, 0, 0, 1]
    assert t[2].dtype == np.float32


def test_unknown_class_raises():
    """A class in the config without a rule is an error, not a silent 0."""
    bad = {**CONFIG, "classes": CONFIG["classes"] + ["crystal"]}
    with pytest.raises(KeyError):
        d.image_targets(tiny_coco({1: 1}, set()), bad)


def test_missing_config_raises(tmp_path):
    """The config is never recomputed: a missing file stops the run."""
    with pytest.raises(FileNotFoundError):
        d.load_target_config(tmp_path / "nope.json")


def test_real_targets_match_saved_counts():
    """Positives per split equal the counts in cnn_targets.json and the
    class-presence counts reported in Phase 1."""
    coco = d.load_coco(d.COCO_PATH)
    cfg = d.load_target_config()
    splits = json.loads(d.SPLITS_PATH.read_text(encoding="utf-8"))
    t = d.image_targets(coco, cfg)
    sums = {s: np.sum([t[i] for i in splits[s]], 0) for s in d.RATIOS}
    expected = {"train": [31, 51, 32], "val": [4, 7, 7], "test": [3, 7, 6]}
    for s in d.RATIOS:
        assert sums[s][:3].tolist() == expected[s]
        con = f"{int(sums[s][3])}/{len(splits[s])}"
        assert con == cfg["positives"][s]


def test_cache_gives_identical_samples():
    """Cached and uncached datasets return the same augmented sample."""
    coco = d.load_coco(d.COCO_PATH)
    norm = json.loads(d.NORM_PATH.read_text(encoding="utf-8"))
    ids = json.loads(d.SPLITS_PATH.read_text(encoding="utf-8"))["train"][:3]
    a = d.PCBDataset(coco, ids, norm, train=True, cache=True)
    b = d.PCBDataset(coco, ids, norm, train=True, cache=False)
    for ds in (a, b):
        ds.set_epoch(3)
    for idx in range(len(ids)):
        a.raw_sample(idx)  # fill the cache first
        for x, y in zip(a.raw_sample(idx), b.raw_sample(idx), strict=True):
            assert np.array_equal(x, y)


def test_batch_has_targets():
    """collate_fn stacks the targets into a (B, 4) float tensor."""
    coco = d.load_coco(d.COCO_PATH)
    norm = json.loads(d.NORM_PATH.read_text(encoding="utf-8"))
    ids = json.loads(d.SPLITS_PATH.read_text(encoding="utf-8"))["val"][:2]
    ds = d.PCBDataset(coco, ids, norm, train=False, target_cfg=CONFIG)
    batch = d.collate_fn([ds[0], ds[1]])
    assert tuple(batch["targets"].shape) == (2, 4)
    assert batch["targets"].dtype.is_floating_point
