"""Appearance descriptor for re-identification across tracking gaps.

Each tracked player maintains a rolling average of HSV colour histograms
computed from its bounding-box crop.  Cosine similarity between
descriptors is used as an additional matching cost when recovering lost
tracks.
"""

from __future__ import annotations

import logging
from collections import deque

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_RESIZE_H: int = 128
_RESIZE_W: int = 64
_BINS_PER_CHANNEL: int = 8
_DESCRIPTOR_DIM: int = _BINS_PER_CHANNEL ** 3  # 512
_HISTORY_LEN: int = 10


class AppearanceModel:
    """Manage per-track HSV histogram descriptors.

    Each track stores the last ``history_len`` normalised histograms and
    exposes a running average for similarity queries.

    Parameters:
        history_len: Number of recent histograms to retain per track.
    """

    def __init__(self, history_len: int = _HISTORY_LEN) -> None:
        self._history_len = history_len
        self._descriptors: dict[int, deque[np.ndarray]] = {}
        self._avg_cache: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        track_id: int,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> None:
        """Compute and store a histogram descriptor for *track_id*.

        Args:
            track_id: Persistent track identifier.
            frame:    Current BGR frame.
            bbox:     ``(x1, y1, x2, y2)`` bounding box.
        """
        desc = self._compute_descriptor(frame, bbox)
        if desc is None:
            return

        if track_id not in self._descriptors:
            self._descriptors[track_id] = deque(maxlen=self._history_len)

        self._descriptors[track_id].append(desc)
        self._avg_cache[track_id] = self._running_average(
            self._descriptors[track_id],
        )

    def get_descriptor(self, track_id: int) -> np.ndarray | None:
        """Return the running-average descriptor for *track_id*, or ``None``."""
        return self._avg_cache.get(track_id)

    def similarity(self, id_a: int, id_b: int) -> float:
        """Cosine similarity between two tracks' average descriptors.

        Returns:
            Similarity in ``[0, 1]``, or ``0.0`` if either descriptor
            is unavailable.
        """
        da = self._avg_cache.get(id_a)
        db = self._avg_cache.get(id_b)
        if da is None or db is None:
            return 0.0
        return self.cosine_similarity(da, db)

    def similarity_to_descriptor(
        self,
        track_id: int,
        descriptor: np.ndarray,
    ) -> float:
        """Cosine similarity between a track's descriptor and a raw descriptor.

        Args:
            track_id:   Track to compare against.
            descriptor: Raw 512-dim histogram vector.

        Returns:
            Similarity in ``[0, 1]``.
        """
        da = self._avg_cache.get(track_id)
        if da is None:
            return 0.0
        return self.cosine_similarity(da, descriptor)

    def compute_raw_descriptor(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        """Compute a histogram descriptor without storing it.

        Useful for matching unassigned detections against lost tracks.
        """
        return self._compute_descriptor(frame, bbox)

    def remove(self, track_id: int) -> None:
        """Purge all data for a track."""
        self._descriptors.pop(track_id, None)
        self._avg_cache.pop(track_id, None)

    def clear(self) -> None:
        """Remove all stored descriptors."""
        self._descriptors.clear()
        self._avg_cache.clear()

    @property
    def tracked_ids(self) -> set[int]:
        """Set of track IDs that have stored descriptors."""
        return set(self._avg_cache.keys())

    # ------------------------------------------------------------------
    # Descriptor computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_descriptor(
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        """Crop, resize, and compute a normalised HSV histogram."""
        h, w = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[2]))
        y2 = min(h, int(bbox[3]))

        if x2 - x1 < 4 or y2 - y1 < 4:
            return None

        crop = frame[y1:y2, x1:x2]
        resized = cv2.resize(crop, (_RESIZE_W, _RESIZE_H),
                             interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

        hist = cv2.calcHist(
            [hsv], [0, 1, 2],
            None,
            [_BINS_PER_CHANNEL, _BINS_PER_CHANNEL, _BINS_PER_CHANNEL],
            [0, 180, 0, 256, 0, 256],
        )
        hist = hist.flatten().astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        return hist

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _running_average(history: deque[np.ndarray]) -> np.ndarray:
        """Element-wise mean of all descriptors in *history*."""
        stacked = np.stack(list(history), axis=0)
        return stacked.mean(axis=0).astype(np.float32)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors, clamped to ``[0, 1]``."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-9 or norm_b < 1e-9:
            return 0.0
        return float(np.clip(np.dot(a, b) / (norm_a * norm_b), 0.0, 1.0))
