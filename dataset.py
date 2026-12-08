"""Phase 1/2: PCB Dataset class and all OpenCV preprocessing.

Run ``python dataset.py`` to:
    1. validate annotations.json (header-only size check, fast),
    2. make (or reuse) splits.json: 70/15/15 by uploader group, seed 42,
    3. compute norm_stats.json on the train split (256x256, no aug) and,
       once, configs/cnn_targets.json (connector threshold = train
       median, never recomputed),
    4. load one training batch and print its shape and the split sizes,
    5. save 10 augmented training samples with boxes to outputs/.

Boxes returned by PCBDataset are xyxy in pixels of the 256x256 output,
edge convention (see geometry.py). Labels are COCO category ids (1-4).
With a target config, each sample also has the Phase 2 CNN target: a
4-vector [IC, CAP, RES, CON] made from the un-augmented annotations
(``image_targets()``). No masks: the project uses boxes only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from coco_utils import print_report, validate_coco
from geometry import scale_boxes, transform_boxes, xywh_to_xyxy

# ---------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
COCO_PATH = ROOT / "annotations.json"
SCORES_PATH = ROOT / "annotation_scores.json"
SOURCES_CSV = ROOT / "sources.csv"
IMAGES_DIR = ROOT / "data" / "images"
SPLITS_PATH = ROOT / "splits.json"
NORM_PATH = ROOT / "norm_stats.json"
TARGET_CONFIG = ROOT / "configs" / "cnn_targets.json"  # CON threshold
CON = "connector"  # the class whose target is "many boxes", not presence
SAMPLES_DIR = ROOT / "outputs" / "augmented"

SEED = 42
IMAGE_SIZE = 256  # direct resize to 256x256 (aspect is distorted)
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
# A group above this share of the images is regrouped. The rule says
# "about 25 %"; 0.26 keeps the 42-image uploader group (25.6 %) whole,
# because splitting it by image leaked it into val/test (DECISIONS.md).
MAX_GROUP_FRAC = 0.26
BATCH_SIZE = 8
N_SAMPLES = 10
MIN_POSITIVES = 3  # warn if a class has fewer images in val or test


@dataclass(frozen=True)
class AugConfig:
    """Training augmentation ranges (validation/test: none)."""

    hflip_p: float = 0.5
    vflip_p: float = 0.5
    max_rotation: float = 15.0  # degrees, +/-
    scale: tuple[float, float] = (0.9, 1.1)
    max_shift: float = 0.10  # fraction of the image size, +/-


# --------------------------------------------------------- COCO helpers
def load_coco(path: Path) -> dict[str, Any]:
    """Read a COCO JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def boxes_by_image(coco: dict) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Map image id -> (xyxy boxes (K, 4), category ids (K,))."""
    grouped: dict[int, list] = defaultdict(list)
    for ann in coco["annotations"]:
        grouped[ann["image_id"]].append(ann)
    out = {}
    for img in coco["images"]:
        anns = grouped[img["id"]]
        boxes = (
            xywh_to_xyxy([a["bbox"] for a in anns])
            if anns
            else (np.zeros((0, 4)))
        )
        labels = np.array([a["category_id"] for a in anns], dtype=np.int64)
        out[img["id"]] = (boxes, labels)
    return out


# ------------------------------------------------------------ splitting
def read_sources(path: Path) -> dict[int, dict[str, str]]:
    """sources.csv rows keyed by image id (Commons page id)."""
    import csv

    with path.open(newline="", encoding="utf-8") as f:
        return {int(r["image_id"]): r for r in csv.DictReader(f)}


def regroup_big(
    groups: dict[int, str], limit: float, key: Any
) -> dict[int, str]:
    """Replace every group larger than ``limit`` using ``key(image_id)``."""
    sizes = Counter(groups.values())
    return {i: key(i) if sizes[g] > limit else g for i, g in groups.items()}


def make_groups(
    ids: list[int], sources: dict[int, dict]
) -> tuple[dict[int, str], str]:
    """Group = uploader. Groups above MAX_GROUP_FRAC (26 %) of the images
    are regrouped by uploader + crawl category, then (if still too big)
    split by image.

    Returns (image id -> group, description of what was done).
    """
    limit = MAX_GROUP_FRAC * len(ids)
    groups = {i: sources[i]["uploader"] for i in ids}
    print_group_sizes(groups, "uploader")
    rule = "group = uploader"
    if max(Counter(groups.values()).values()) > limit:
        groups = regroup_big(
            groups,
            limit,
            lambda i: (
                f"{sources[i]['uploader']}|{sources[i]['crawl_category']}"
            ),
        )
        rule += (
            f"; any group above {limit_txt()} of the images (more than "
            f"{limit:.1f} of {len(ids)}) regrouped by uploader + "
            "crawl_category"
        )
        print_group_sizes(groups, "uploader + crawl_category (big groups)")
    if max(Counter(groups.values()).values()) > limit:
        groups = regroup_big(groups, limit, lambda i: f"image:{i}")
        rule += f"; still above {limit_txt()} -> split by image"
    return groups, rule


def limit_txt() -> str:
    """The group-size limit as text, e.g. '26 %'."""
    return f"{MAX_GROUP_FRAC:.0%}".replace("%", " %")


def print_group_sizes(groups: dict[int, str], rule: str) -> None:
    """Print the number of groups and the 5 largest (share of images)."""
    sizes = Counter(groups.values())
    print(f"groups by {rule}: {len(sizes)} groups")
    for name, n in sizes.most_common(5):
        print(f"  {n:4d} images ({n / len(groups):5.1%})  {name[:50]}")


def assign_splits(groups: dict[int, str], seed: int) -> dict[str, list]:
    """Put whole groups into train/val/test, close to RATIOS.

    Groups are shuffled (seed), then taken largest first; each goes to
    the split that is furthest below its target number of images.
    """
    members: dict[str, list[int]] = defaultdict(list)
    for image_id, g in sorted(groups.items()):
        members[g].append(image_id)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(members[g]))  # stable: ties stay shuffled
    target = {s: r * len(groups) for s, r in RATIOS.items()}
    splits: dict[str, list[int]] = {s: [] for s in RATIOS}
    for g in order:
        best = max(splits, key=lambda s: target[s] - len(splits[s]))
        splits[best].extend(members[g])
    return {s: sorted(v) for s, v in splits.items()}


def class_counts(coco: dict, splits: dict[str, list]) -> None:
    """Print, per class, how many images in each split contain it."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    present = defaultdict(set)
    for ann in coco["annotations"]:
        present[ann["category_id"]].add(ann["image_id"])
    print(f"{'class':<20}" + "".join(f"{s:>8}" for s in splits))
    for cid, name in names.items():
        row = [len(present[cid] & set(splits[s])) for s in splits]
        print(f"{name:<20}" + "".join(f"{n:>8}" for n in row))
        if min(row[1:]) < MIN_POSITIVES:
            print(
                f"  WARNING: '{name}' has fewer than {MIN_POSITIVES} "
                "images in val or test"
            )


def uploader_table(splits: dict[str, list], sources: dict, top: int) -> None:
    """Print where the images of the largest uploaders went."""
    where = {i: s for s, ids in splits.items() for i in ids}
    counts: dict[str, Counter] = defaultdict(Counter)
    for image_id, split in where.items():
        counts[sources[image_id]["uploader"]][split] += 1
    biggest = sorted(counts, key=lambda u: -sum(counts[u].values()))[:top]
    print(
        f"{'uploader (top ' + str(top) + ')':<24}"
        + "".join(f"{s:>7}" for s in splits)
    )
    for u in biggest:
        print(f"{u[:23]:<24}" + "".join(f"{counts[u][s]:>7}" for s in splits))


def box_counts(coco: dict, splits: dict[str, list]) -> None:
    """Print the number of boxes per class in each split."""
    where = {i: s for s, ids in splits.items() for i in ids}
    counts: dict[int, Counter] = defaultdict(Counter)
    for ann in coco["annotations"]:
        counts[ann["category_id"]][where[ann["image_id"]]] += 1
    print(f"{'boxes per class':<20}" + "".join(f"{s:>8}" for s in splits))
    for cat in coco["categories"]:
        row = [counts[cat["id"]][s] for s in splits]
        print(f"{cat['name']:<20}" + "".join(f"{n:>8}" for n in row))


def keep_uploaders_together(
    splits: dict[str, list], sources: dict
) -> list[dict[str, Any]]:
    """Move images so that every uploader is in one split only.

    An uploader regrouped by crawl category can end up in two splits;
    such images move to the split holding most of that uploader's
    images. Changes ``splits`` in place and returns the moves made.
    """
    where = {i: s for s, ids in splits.items() for i in ids}
    by_uploader: dict[str, Counter] = defaultdict(Counter)
    for image_id, split in where.items():
        by_uploader[sources[image_id]["uploader"]][split] += 1
    moves = []
    for image_id, split in sorted(where.items()):
        counts = by_uploader[sources[image_id]["uploader"]]
        home = counts.most_common(1)[0][0]
        if split != home:
            splits[split].remove(image_id)
            splits[home] = sorted(splits[home] + [image_id])
            moves.append(
                {
                    "image_id": image_id,
                    "from": split,
                    "to": home,
                    "reason": "keep each uploader in one split",
                }
            )
    return moves


def report_splits(coco: dict, sources: dict, splits: dict[str, list]) -> None:
    """Print split sizes, uploaders in several splits, class presence,
    top uploaders per split and boxes per class."""
    total = sum(len(v) for v in splits.values())
    for s, members in splits.items():
        print(
            f"{s:<5}: {len(members):4d} images "
            f"({len(members) / total:.1%}, target {RATIOS[s]:.0%})"
        )
    where = {i: s for s, ids in splits.items() for i in ids}
    homes: dict[str, set] = defaultdict(set)
    for image_id, split in where.items():
        homes[sources[image_id]["uploader"]].add(split)
    several = sorted(u for u, h in homes.items() if len(h) > 1)
    print(f"uploaders in more than one split: {len(several)} {several}")
    class_counts(coco, splits)
    uploader_table(splits, sources, top=5)
    box_counts(coco, splits)


def make_splits(coco: dict, sources: dict, seed: int) -> dict[str, Any]:
    """Build splits.json content (groups -> splits -> uploader fix) and
    print the checks."""
    ids = sorted(img["id"] for img in coco["images"])
    groups, rule = make_groups(ids, sources)
    splits = assign_splits(groups, seed)
    moves = keep_uploaders_together(splits, sources)
    report_splits(coco, sources, splits)
    return {
        "seed": seed,
        "ratios": RATIOS,
        "max_group_frac": MAX_GROUP_FRAC,
        "grouping": rule,
        "assignment": "whole groups, shuffled with the seed and taken "
        "largest first, each into the split furthest below its target; "
        "then any uploader in two splits is moved into the split holding "
        "most of their images (see moved)",
        "moved": moves,
        **splits,
    }


# ----------------------------------------------- OpenCV preprocessing
def read_rgb(path: Path) -> np.ndarray:
    """Read an image file as 8-bit RGB (H, W, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_sample(
    img: np.ndarray, boxes: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resize straight to size x size; scale boxes with it (no shift)."""
    h, w = img.shape[:2]
    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return out, scale_boxes(boxes, size / w, size / h)


def affine_matrix(
    size: int,
    angle: float = 0.0,
    scale: float = 1.0,
    shift: tuple[float, float] = (0.0, 0.0),
    hflip: bool = False,
    vflip: bool = False,
) -> np.ndarray:
    """2x3 matrix (cv2 centre convention) for a size x size image.

    Order: flip, then rotate + scale about the centre, then shift (in
    pixels). Deterministic, so tests can build exact cases.
    """
    c = (size - 1) / 2.0
    flip = np.array(
        [
            [-1.0 if hflip else 1.0, 0, 0],
            [0, -1.0 if vflip else 1.0, 0],
            [0, 0, 1.0],
        ]
    )
    flip[0, 2] = size - 1 if hflip else 0.0
    flip[1, 2] = size - 1 if vflip else 0.0
    rot = np.vstack(
        [cv2.getRotationMatrix2D((c, c), angle, scale), [0, 0, 1.0]]
    )
    rot[0, 2] += shift[0]
    rot[1, 2] += shift[1]
    return (rot @ flip)[:2]


def random_params(
    rng: np.random.Generator, size: int, aug: AugConfig
) -> dict[str, Any]:
    """Draw one set of augmentation parameters from the AugConfig ranges
    (angle, scale, shift in pixels, hflip, vflip; drawn in this order)."""
    return {
        "angle": rng.uniform(-aug.max_rotation, aug.max_rotation),
        "scale": rng.uniform(*aug.scale),
        "shift": tuple(rng.uniform(-aug.max_shift, aug.max_shift, 2) * size),
        "hflip": bool(rng.random() < aug.hflip_p),
        "vflip": bool(rng.random() < aug.vflip_p),
    }


def random_matrix(
    rng: np.random.Generator, size: int, aug: AugConfig
) -> np.ndarray:
    """Draw one random augmentation matrix from the AugConfig ranges."""
    return affine_matrix(size, **random_params(rng, size, aug))


def apply_affine(
    img: np.ndarray, boxes: np.ndarray, labels: np.ndarray, matrix: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Warp the image with cv2.warpAffine and move the boxes the same way.

    Boxes are clipped; a box is dropped (with its label) when less than
    30 % of it stays inside the image. Returns (image, boxes, labels).
    """
    size = img.shape[0]
    warped = cv2.warpAffine(
        img,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    kept, keep = transform_boxes(boxes, matrix, size, size)
    return warped, kept, labels[keep]


def normalize(
    img: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> torch.Tensor:
    """uint8 RGB (H, W, 3) -> normalized float tensor (3, H, W)."""
    x = (img.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def denormalize(
    x: torch.Tensor, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Inverse of normalize: tensor (3, H, W) -> uint8 RGB (H, W, 3)."""
    img = x.numpy().transpose(1, 2, 0) * std + mean
    return (img.clip(0, 1) * 255).round().astype(np.uint8)


# --------------------------------------------------------------- dataset
class PCBDataset(Dataset):
    """PCB images + boxes from COCO, for one split.

    Each item is a dict: image (3, 256, 256) float tensor, boxes (K, 4)
    float tensor (xyxy, 256x256 pixels, edge convention), labels (K,)
    int64 category ids, image_id int and, if ``target_cfg`` is given,
    target (4,) float tensor. Training items are augmented with a seed
    from (seed, epoch, index), so runs are reproducible. With ``cache``
    each image is decoded and resized once and kept in memory; the
    augmentation runs after the resize, so the output is the same.
    """

    def __init__(
        self,
        coco: dict,
        image_ids: list[int],
        norm: dict,
        train: bool,
        seed: int = SEED,
        aug: AugConfig = AugConfig(),
        target_cfg: dict | None = None,
        cache: bool = True,
    ) -> None:
        self.files = {img["id"]: img["file_name"] for img in coco["images"]}
        self.targets = boxes_by_image(coco)
        self.ids = list(image_ids)
        self.mean = np.array(norm["mean"], dtype=np.float32)
        self.std = np.array(norm["std"], dtype=np.float32)
        self.train, self.seed, self.aug = train, seed, aug
        self.epoch = 0
        self.image_target = (
            image_targets(coco, target_cfg) if target_cfg else None
        )
        self.cache: dict[int, tuple] | None = {} if cache else None

    def set_epoch(self, epoch: int) -> None:
        """Change the epoch, so augmentations differ between epochs."""
        self.epoch = epoch

    def __len__(self) -> int:
        """Number of images in this split."""
        return len(self.ids)

    def resized(self, image_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Image resized to IMAGE_SIZE and its boxes (cached if enabled).

        Callers must not change the returned arrays in place.
        """
        if self.cache is not None and image_id in self.cache:
            return self.cache[image_id]
        img = read_rgb(IMAGES_DIR / self.files[image_id])
        out = resize_sample(img, self.targets[image_id][0], IMAGE_SIZE)
        if self.cache is not None:
            self.cache[image_id] = out
        return out

    def aug_params(self, idx: int) -> dict[str, Any]:
        """The augmentation parameters sample ``idx`` gets in this epoch
        (same seeded draw as raw_sample; used for figure captions)."""
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        return random_params(rng, IMAGE_SIZE, self.aug)

    def raw_sample(self, idx: int) -> tuple[np.ndarray, ...]:
        """Resized (and, in training, augmented) uint8 image + targets."""
        image_id = self.ids[idx]
        img, boxes = self.resized(image_id)
        labels = self.targets[image_id][1]
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, idx])
            matrix = random_matrix(rng, IMAGE_SIZE, self.aug)
            img, boxes, labels = apply_affine(img, boxes, labels, matrix)
        return img, boxes, labels

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """One sample as tensors (see the class docstring)."""
        img, boxes, labels = self.raw_sample(idx)
        item = {
            "image": normalize(img, self.mean, self.std),
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(
                -1, 4
            ),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": self.ids[idx],
        }
        if self.image_target is not None:
            item["target"] = torch.from_numpy(
                self.image_target[self.ids[idx]].copy()
            )
        return item


def collate_fn(batch: list[dict]) -> dict[str, Any]:
    """Stack images (and targets); keep boxes/labels as lists (their
    count varies)."""
    out = {
        "images": torch.stack([b["image"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "image_ids": torch.tensor([b["image_id"] for b in batch]),
    }
    if "target" in batch[0]:
        out["targets"] = torch.stack([b["target"] for b in batch])
    return out


# ------------------------------------------------------- normalization
def compute_norm_stats(coco: dict, train_ids: list[int]) -> dict:
    """Per-channel RGB mean/std of the train split at 256x256, no aug."""
    files = {img["id"]: img["file_name"] for img in coco["images"]}
    total = np.zeros(3)
    total_sq = np.zeros(3)
    n = 0
    for image_id in train_ids:
        img = read_rgb(IMAGES_DIR / files[image_id])
        img = cv2.resize(
            img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA
        )
        x = img.reshape(-1, 3).astype(np.float64) / 255.0
        total += x.sum(0)
        total_sq += (x**2).sum(0)
        n += len(x)
    mean = total / n
    std = np.sqrt(total_sq / n - mean**2)
    return {
        "mean": mean.round(5).tolist(),
        "std": std.round(5).tolist(),
        "size": IMAGE_SIZE,
        "split": "train",
        "images": len(train_ids),
    }


# --------------------------------------------------------- CNN targets
def connector_counts(coco: dict, image_ids: list[int]) -> list[int]:
    """Number of DINO connector boxes in each of the given images."""
    con = next(c["id"] for c in coco["categories"] if c["name"] == CON)
    count = Counter(
        a["image_id"] for a in coco["annotations"] if a["category_id"] == con
    )
    return [count[i] for i in image_ids]


def load_target_config(path: Path = TARGET_CONFIG) -> dict[str, Any]:
    """Read the CNN target config (configs/cnn_targets.json).

    Input: the file path. Output: the config dict. Stops with an error if
    the file is missing: it must be made once from the train split by
    ``python dataset.py`` (``target_config()``), never on val or test.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `python dataset.py` once to create it"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def image_targets(coco: dict, config: dict) -> dict[int, np.ndarray]:
    """Image id -> float32 target, one value per class in config order.

    Presence classes: 1 if the image has at least 1 box of the class.
    Connector: 1 if it has at least ``connector_min_boxes`` boxes.
    Uses the un-augmented annotations, so augmentation never changes a
    label. An unknown class in the config raises KeyError.
    """
    name_of = {c["id"]: c["name"] for c in coco["categories"]}
    counts: dict[int, Counter] = defaultdict(Counter)
    for ann in coco["annotations"]:
        counts[ann["image_id"]][name_of[ann["category_id"]]] += 1
    need = {c: 1 for c in config["presence_classes"]}
    need[CON] = config["connector_min_boxes"]
    return {
        img["id"]: np.array(
            [
                float(counts[img["id"]][c] >= need[c])
                for c in config["classes"]
            ],
            dtype=np.float32,
        )
        for img in coco["images"]
    }


def target_config(coco: dict, splits: dict[str, Any]) -> dict[str, Any]:
    """Load the CNN target config, or create it once from the train split.

    The connector threshold is the median connector-box count of the
    train images (rounded up). An existing file is never recomputed, so
    the threshold is never re-picked on val or test.
    """
    if TARGET_CONFIG.exists():
        return json.loads(TARGET_CONFIG.read_text(encoding="utf-8"))
    median = statistics.median(connector_counts(coco, splits["train"]))
    k = math.ceil(median)
    config = {
        "classes": [c["name"] for c in coco["categories"]],
        "presence_classes": [
            c["name"] for c in coco["categories"] if c["name"] != CON
        ],
        "connector_min_boxes": k,
        "connector_rule": "positive if DINO drew >= connector_min_boxes "
        "connector boxes in the image (DINO boxes, not real connectors)",
        "computed_from": f"median connector-box count over the "
        f"{len(splits['train'])} train images of splits.json, rounded up",
        "train_median": median,
        "positives": {
            s: f"{sum(n >= k for n in connector_counts(coco, splits[s]))}"
            f"/{len(splits[s])}"
            for s in RATIOS
        },
        "never_recompute_on": ["val", "test"],
    }
    TARGET_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    TARGET_CONFIG.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return config


# ---------------------------------------------------------------- main
def draw_boxes(
    img: np.ndarray, boxes: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Copy of a uint8 image with each box and its category id in green.

    Used for the saved samples and the TensorBoard images (train.py).
    """
    out = img.copy()
    for (x1, y1, x2, y2), label in zip(boxes, labels, strict=True):
        cv2.rectangle(
            out,
            (round(x1), round(y1)),
            (round(x2) - 1, round(y2) - 1),
            (0, 255, 0),
            1,
        )
        cv2.putText(
            out,
            str(label),
            (round(x1), max(round(y1) - 2, 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (0, 255, 0),
            1,
        )
    return out


def before_after(ds: PCBDataset, idx: int) -> np.ndarray:
    """One training sample side by side: left the resized photo with its
    original boxes, right the same photo after this epoch's augmentation
    with the transformed boxes (white 8 px gap between them)."""
    image_id = ds.ids[idx]
    img, boxes = ds.resized(image_id)
    before = draw_boxes(img, boxes, ds.targets[image_id][1])
    after = draw_boxes(*ds.raw_sample(idx))
    gap = np.full((img.shape[0], 8, 3), 255, dtype=np.uint8)
    return np.hstack([before, gap, after])


def save_samples(ds: PCBDataset, n: int, out_dir: Path) -> None:
    """Draw boxes on n augmented training samples and save them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(min(n, len(ds))):
        img = cv2.cvtColor(draw_boxes(*ds.raw_sample(idx)), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / f"sample_{idx:02d}_{ds.ids[idx]}.jpg"), img)


def get_splits(coco: dict, resplit: bool) -> dict[str, Any]:
    """Load splits.json, or make and save it (first run or --resplit)."""
    if SPLITS_PATH.exists() and not resplit:
        print(f"using existing {SPLITS_PATH.name}")
        return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    splits = make_splits(coco, read_sources(SOURCES_CSV), SEED)
    SPLITS_PATH.write_text(json.dumps(splits, indent=1), encoding="utf-8")
    return splits


def main() -> None:
    """Validate, split, normalize, load one batch, save samples."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--resplit", action="store_true", help="make splits.json again"
    )
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    errors = validate_coco(
        COCO_PATH, IMAGES_DIR, SCORES_PATH, full_decode=False
    )
    print_report(errors)
    if errors:
        sys.exit(1)
    coco = load_coco(COCO_PATH)
    splits = get_splits(coco, args.resplit)
    norm = compute_norm_stats(coco, splits["train"])
    NORM_PATH.write_text(json.dumps(norm, indent=1), encoding="utf-8")
    print(f"norm stats (train): mean {norm['mean']} std {norm['std']}")
    targets = target_config(coco, splits)
    print(
        f"CON threshold: >= {targets['connector_min_boxes']} boxes "
        f"(train median {targets['train_median']}, {TARGET_CONFIG.name})"
    )
    train = PCBDataset(
        coco, splits["train"], norm, train=True, target_cfg=targets
    )
    loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(SEED),
    )
    batch = next(iter(loader))
    print(
        f"batch images: {tuple(batch['images'].shape)} {batch['images'].dtype}"
    )
    print(f"boxes per image: {[len(b) for b in batch['boxes']]}")
    print(
        f"batch targets: {tuple(batch['targets'].shape)} [IC, CAP, RES, CON]"
    )
    print("split sizes: " + ", ".join(f"{s} {len(splits[s])}" for s in RATIOS))
    save_samples(train, N_SAMPLES, SAMPLES_DIR)
    print(f"{N_SAMPLES} augmented samples in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
