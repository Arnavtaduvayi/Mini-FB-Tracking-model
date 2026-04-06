"""Shared helper functions used across the pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from ``[x1, y1, x2, y2]`` to ``[cx, cy, w, h]``.

    Args:
        boxes: ``(N, 4)`` array in ``xyxy`` format.

    Returns:
        ``(N, 4)`` array in ``xywh`` (centre) format.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    out = np.empty_like(boxes)
    out[..., 0] = (boxes[..., 0] + boxes[..., 2]) / 2  # cx
    out[..., 1] = (boxes[..., 1] + boxes[..., 3]) / 2  # cy
    out[..., 2] = boxes[..., 2] - boxes[..., 0]         # w
    out[..., 3] = boxes[..., 3] - boxes[..., 1]         # h
    return out


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from ``[cx, cy, w, h]`` to ``[x1, y1, x2, y2]``.

    Args:
        boxes: ``(N, 4)`` array in ``xywh`` format.

    Returns:
        ``(N, 4)`` array in ``xyxy`` format.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    half_w = boxes[..., 2] / 2
    half_h = boxes[..., 3] / 2
    out = np.empty_like(boxes)
    out[..., 0] = boxes[..., 0] - half_w
    out[..., 1] = boxes[..., 1] - half_h
    out[..., 2] = boxes[..., 0] + half_w
    out[..., 3] = boxes[..., 1] + half_h
    return out


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two ``xyxy`` boxes.

    Args:
        box_a: ``[x1, y1, x2, y2]``.
        box_b: ``[x1, y1, x2, y2]``.

    Returns:
        IoU score in ``[0, 1]``.
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def crop_bbox(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Crop a bounding-box region from a frame (clipped to image bounds).

    Args:
        frame: ``(H, W, 3)`` BGR image.
        bbox:  ``[x1, y1, x2, y2]`` coordinates.

    Returns:
        Cropped BGR sub-image.
    """
    h, w = frame.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w, int(bbox[2]))
    y2 = min(h, int(bbox[3]))
    return frame[y1:y2, x1:x2].copy()


def ensure_directory(path: str) -> None:
    """Create *path* and all parents if they do not already exist.

    Args:
        path: Directory path to create.
    """
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)
