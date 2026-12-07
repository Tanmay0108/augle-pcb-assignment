"""Box transform test [PDF: boxes adjust correctly].

Synthetic black images with white rectangles go through the same
OpenCV code as training (dataset.resize_sample / apply_affine). The
transformed box must match the bounding box of the white pixels:
every edge within 1 px, and IoU >= 0.98 on one large (200 px)
rectangle with mild transforms. Small boxes are checked by edges only,
because a 1 px error costs a small box much more IoU.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dataset import affine_matrix, apply_affine, resize_sample
from geometry import iou_matrix

SIZE = 256
RECTS = np.array(
    [
        [40, 50, 110, 90],  # medium
        [150, 140, 200, 220],  # tall
        [120, 30, 135, 45],  # small (15 px)
    ],
    dtype=float,
)

CASES = {
    "hflip": {"hflip": True},
    "vflip": {"vflip": True},
    "rotate_+15": {"angle": 15.0},
    "rotate_-15": {"angle": -15.0},
    "scale_0.9": {"scale": 0.9},
    "scale_1.1": {"scale": 1.1},
    "shift": {"shift": (20.0, -15.0)},
    "combined": {
        "angle": 10.0,
        "scale": 1.05,
        "shift": (12.0, 8.0),
        "hflip": True,
        "vflip": True,
    },
}


def draw(rect: np.ndarray, w: int = SIZE, h: int = SIZE) -> np.ndarray:
    """Black RGB image with one white rectangle (edge coordinates)."""
    img = np.zeros((h, w, 3), np.uint8)
    x1, y1, x2, y2 = rect.astype(int)
    img[y1:y2, x1:x2] = 255
    return img


def white_box(img: np.ndarray) -> np.ndarray:
    """Bounding box (edge coordinates) of pixels brighter than 127."""
    ys, xs = np.nonzero(img[:, :, 0] > 127)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def assert_edges(pred: np.ndarray, truth: np.ndarray) -> None:
    """Every edge of pred within 1 px of truth."""
    assert np.abs(pred - truth).max() <= 1.0, (pred, truth)


@pytest.mark.parametrize("name", CASES)
def test_each_transform_keeps_boxes_on_rectangles(name: str) -> None:
    """Each transform alone and combined, with several rectangles."""
    matrix = affine_matrix(SIZE, **CASES[name])
    labels = np.arange(len(RECTS))
    _, boxes, kept = apply_affine(draw(RECTS[0]), RECTS, labels, matrix)
    assert len(kept) == len(RECTS)
    for box, label in zip(boxes, kept, strict=True):
        warped, _, _ = apply_affine(
            draw(RECTS[label]), RECTS[:1], labels[:1], matrix
        )
        assert_edges(box, white_box(warped))


def test_hflip_exact_edge_convention() -> None:
    """A horizontal flip maps [x1, x2] to [W - x2, W - x1] exactly."""
    matrix = affine_matrix(SIZE, hflip=True)
    _, boxes, _ = apply_affine(draw(RECTS[0]), RECTS[:1], np.zeros(1), matrix)
    np.testing.assert_allclose(boxes[0], [146, 50, 216, 90], atol=1e-9)


def test_large_box_iou() -> None:
    """IoU >= 0.98 on a 200 px rectangle with mild transforms."""
    rect = np.array([[28, 28, 228, 228]], float)
    matrix = affine_matrix(SIZE, angle=5.0, scale=0.95, shift=(3.0, 2.0))
    warped, boxes, _ = apply_affine(draw(rect[0]), rect, np.zeros(1), matrix)
    truth = white_box(warped)
    assert_edges(boxes[0], truth)
    assert iou_matrix(boxes, truth[None])[0, 0] >= 0.98


def test_non_square_resize() -> None:
    """400x300 image resized to 256x256: boxes scale with the image."""
    rect = np.array([[60, 45, 300, 210]], float)
    img = draw(rect[0], w=400, h=300)
    out, boxes = resize_sample(img, rect, SIZE)
    assert out.shape == (SIZE, SIZE, 3)
    assert_edges(boxes[0], white_box(out))


def test_border_clipping() -> None:
    """A box pushed partly out of the image is clipped to the border."""
    rect = np.array([[10, 100, 60, 150]], float)
    matrix = affine_matrix(SIZE, shift=(-30.0, 0.0))
    warped, boxes, kept = apply_affine(
        draw(rect[0]), rect, np.zeros(1), matrix
    )
    assert len(kept) == 1
    assert boxes[0][0] == 0.0
    assert_edges(boxes[0], white_box(warped))


@pytest.mark.parametrize(("shift", "kept"), [(-40.0, 1), (-50.0, 0)])
def test_thirty_percent_rule(shift: float, kept: int) -> None:
    """40 % visible is kept; 20 % visible is dropped with its label."""
    rect = np.array([[10, 100, 60, 150]], float)
    matrix = affine_matrix(SIZE, shift=(shift, 0.0))
    _, boxes, labels = apply_affine(draw(rect[0]), rect, np.array([3]), matrix)
    assert len(boxes) == kept
    assert len(labels) == kept


def test_white_pixels_cv2_sanity() -> None:
    """The helper itself: an untransformed rectangle gives its own box."""
    assert_edges(white_box(draw(RECTS[1])), RECTS[1])
    assert cv2.countNonZero(draw(RECTS[2])[:, :, 0]) == 15 * 15
