"""Shared helper functions used across the pipeline."""

from __future__ import annotations

import numpy as np


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from ``[x1, y1, x2, y2]`` to ``[cx, cy, w, h]``.

    Args:
        boxes: ``(N, 4)`` array in ``xyxy`` format.

    Returns:
        ``(N, 4)`` array in ``xywh`` (centre) format.
    """
    raise NotImplementedError


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert bounding boxes from ``[cx, cy, w, h]`` to ``[x1, y1, x2, y2]``.

    Args:
        boxes: ``(N, 4)`` array in ``xywh`` format.

    Returns:
        ``(N, 4)`` array in ``xyxy`` format.
    """
    raise NotImplementedError


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two ``xyxy`` boxes.

    Args:
        box_a: ``[x1, y1, x2, y2]``.
        box_b: ``[x1, y1, x2, y2]``.

    Returns:
        IoU score in ``[0, 1]``.
    """
    raise NotImplementedError


def crop_bbox(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Crop a bounding-box region from a frame (clipped to image bounds).

    Args:
        frame: ``(H, W, 3)`` BGR image.
        bbox:  ``[x1, y1, x2, y2]`` coordinates.

    Returns:
        Cropped BGR sub-image.
    """
    raise NotImplementedError


def ensure_directory(path: str) -> None:
    """Create *path* and all parents if they do not already exist.

    Args:
        path: Directory path to create.
    """
    raise NotImplementedError
