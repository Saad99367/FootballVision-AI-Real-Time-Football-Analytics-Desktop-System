"""Geometry helpers for bounding boxes, distances, IoU, and smoothing."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import math
import numpy as np


BBox = Tuple[float, float, float, float]
Point2D = Tuple[float, float]


def bbox_center(bbox: BBox) -> Point2D:
    """Return the (cx, cy) center of an [x1, y1, x2, y2] bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def bbox_bottom_center(bbox: BBox) -> Point2D:
    """Return the bottom-center (x, y) ground-contact point of a bounding box."""
    x1, _, x2, y2 = bbox
    return ((x1 + x2) * 0.5, float(y2))


def bbox_width_height(bbox: BBox) -> Tuple[float, float]:
    """Return (width, height) of a bounding box."""
    x1, y1, x2, y2 = bbox
    return (max(0.0, x2 - x1), max(0.0, y2 - y1))


def bbox_area(bbox: BBox) -> float:
    """Return area of an [x1, y1, x2, y2] bounding box."""
    w, h = bbox_width_height(bbox)
    return w * h


def clip_bbox(bbox: BBox, width: int, height: int) -> BBox:
    """Clamp bounding box coordinates to image boundaries."""
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(width - 1), float(x1)))
    y1 = max(0.0, min(float(height - 1), float(y1)))
    x2 = max(0.0, min(float(width - 1), float(x2)))
    y2 = max(0.0, min(float(height - 1), float(y2)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def euclidean_distance(p1: Point2D, p2: Point2D) -> float:
    """Compute Euclidean distance between two 2D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection over Union (IoU) for two [x1, y1, x2, y2] boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    union = bbox_area(box_a) + bbox_area(box_b) - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU matrix of shape (N, M) for two sets of xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-6), 0.0).astype(np.float32)


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
) -> np.ndarray:
    """Pure NumPy class-agnostic Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-6), 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def ema_point(
    prev: Optional[Point2D],
    curr: Point2D,
    alpha: float = 0.35,
) -> Point2D:
    """Exponential moving average for a 2D coordinate."""
    if prev is None:
        return curr
    a = max(0.0, min(1.0, alpha))
    return (a * curr[0] + (1.0 - a) * prev[0], a * curr[1] + (1.0 - a) * prev[1])
