"""Pure NumPy bounding-box maths, shared by collect_and_annotate.py and
dataset.py. No OpenCV, no I/O.

Pixel convention (used everywhere in this project):
    Boxes use *edge* coordinates. Pixel column i covers x in [i, i + 1).
    A box [x1, y1, x2, y2] that exactly covers columns 10..19 is
    x1 = 10, x2 = 20. COCO bbox [x, y, w, h] uses the same convention.

    cv2.warpAffine uses *centre* coordinates: the centre of pixel i is
    at x = i. So before applying an affine matrix M to a box corner we
    subtract 0.5 (edge -> centre), and add 0.5 back afterwards.
    cv2.resize maps pixel edges to pixel edges, so a resize is a plain
    scale of edge coordinates with no shift.
"""

from __future__ import annotations

import numpy as np

MIN_VISIBLE = 0.3  # drop a box if less than 30 % of it stays visible


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """[x1, y1, x2, y2] -> COCO [x, y, w, h]. Input/output shape (N, 4)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = boxes.copy()
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """COCO [x, y, w, h] -> [x1, y1, x2, y2]. Input/output shape (N, 4)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = boxes.copy()
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of each xyxy box (0 for empty or inverted boxes). Shape (N,)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return w * h


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every xyxy box in a (N, 4) and b (M, 4). Shape (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip xyxy boxes to the image [0, width] x [0, height]."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes


def scale_boxes(boxes: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Scale xyxy boxes for an image resize (edge convention, no shift)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return boxes * np.array([sx, sy, sx, sy])


def box_corners(boxes: np.ndarray) -> np.ndarray:
    """The 4 corners of each xyxy box. Shape (N, 4, 2)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1, y1, x2, y2 = boxes.T
    return np.stack(
        [
            np.stack([x1, y1], 1),
            np.stack([x2, y1], 1),
            np.stack([x2, y2], 1),
            np.stack([x1, y2], 1),
        ],
        axis=1,
    )


def affine_boxes(boxes: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 2x3 cv2-style affine matrix to xyxy boxes.

    The 4 corners are moved (with the 0.5 edge/centre shift) and the
    new box is their min/max envelope. Rotation makes it a bit looser
    than the object. Output is not clipped. Shape (N, 4).
    """
    corners = box_corners(boxes) - 0.5
    m = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    moved = corners @ m[:, :2].T + m[:, 2] + 0.5
    return np.concatenate([moved.min(axis=1), moved.max(axis=1)], axis=1)


def transform_boxes(
    boxes: np.ndarray,
    matrix: np.ndarray,
    width: int,
    height: int,
    min_visible: float = MIN_VISIBLE,
) -> tuple[np.ndarray, np.ndarray]:
    """Affine-transform, clip and filter boxes for a width x height output.

    A box is dropped when less than ``min_visible`` of its transformed
    area is inside the image. Returns (kept boxes (K, 4), keep mask (N,)).
    """
    moved = affine_boxes(boxes, matrix)
    clipped = clip_boxes(moved, width, height)
    full, visible = box_area(moved), box_area(clipped)
    keep = (visible > 0) & (visible >= min_visible * np.maximum(full, 1e-12))
    return clipped[keep], keep
