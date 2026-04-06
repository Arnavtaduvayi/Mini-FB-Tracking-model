"""Multi-object tracking with persistent IDs.

Receives per-frame :class:`~src.detection.Detection` lists and associates
them across time using ByteTrack (via the *supervision* library) to produce
stable :class:`TrackedPlayer` objects that persist through occlusions and
brief disappearances.  The football is tracked separately as a special
track with ``track_id = -1``.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import supervision as sv

from src.detection import Detection

if TYPE_CHECKING:
    from config import Config

logger = logging.getLogger(__name__)

BALL_TRACK_ID: int = -1
HISTORY_MAXLEN: int = 60
VELOCITY_WINDOW: int = 5
CAMERA_CUT_DISPLACEMENT_RATIO: float = 0.25
CAMERA_CUT_TRACK_FRACTION: float = 0.75
_ZOOM_CHANGE_RATIO_DEFAULT: float = 0.35


@dataclass
class TrackedPlayer:
    """A tracked player (or ball) with motion history.

    Attributes:
        track_id:         Persistent ID across frames (``-1`` for the football).
        bbox:             ``(x1, y1, x2, y2)`` pixel coordinates.
        confidence:       Latest detection confidence.
        center:           ``(cx, cy)`` centre of the bounding box.
        velocity:         ``(vx, vy)`` in pixels/frame, averaged over the
                          last :data:`VELOCITY_WINDOW` positions.
        position_history: Rolling buffer of the last :data:`HISTORY_MAXLEN`
                          centre-point positions.
        is_active:        ``True`` while the tracker still considers this
                          track alive.
    """

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    center: tuple[float, float]
    velocity: tuple[float, float] = (0.0, 0.0)
    position_history: deque[tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=HISTORY_MAXLEN)
    )
    is_active: bool = True


class PlayerTracker:
    """Assign persistent IDs to detected players across frames.

    Uses :class:`supervision.ByteTrack` for data-association and adds
    velocity estimation, position history, and automatic camera-cut
    detection on top.

    Parameters:
        config: Pipeline configuration — ``confidence_threshold``,
                ``max_track_age``, and ``iou_threshold`` are read from
                here.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._byte_track = sv.ByteTrack(
            track_activation_threshold=config.confidence_threshold,
            lost_track_buffer=config.max_track_age,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )
        self._tracks: dict[int, TrackedPlayer] = {}
        self._ball_track: TrackedPlayer | None = None
        self._frame_index: int = 0
        self._prev_centers: dict[int, tuple[float, float]] = {}
        self._prev_bbox_areas: dict[int, float] = {}

        logger.info(
            "PlayerTracker initialised (lost_track_buffer=%d, activation_thresh=%.2f).",
            config.max_track_age,
            config.confidence_threshold,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        persons: list[Detection],
        balls: list[Detection],
        frame_shape: tuple[int, ...] | None = None,
    ) -> list[TrackedPlayer]:
        """Feed one frame's detections and return all active tracks.

        Args:
            persons:     Person detections for this frame.
            balls:       Sports-ball detections for this frame.
            frame_shape: ``(H, W, …)`` of the current frame.  Required
                         for camera-cut detection; pass ``None`` to skip
                         that check.

        Returns:
            Every :class:`TrackedPlayer` whose ``is_active`` flag is
            ``True``, including the ball track when visible.
        """
        self._frame_index += 1

        sv_dets = self._detections_to_sv(persons)
        tracked = self._byte_track.update_with_detections(sv_dets)

        new_centers = self._extract_centers(tracked)

        is_cut = frame_shape is not None and self._is_camera_cut(
            new_centers, frame_shape
        )
        is_zoom = self._is_zoom_change(tracked)

        if is_cut or is_zoom:
            label = "Camera cut" if is_cut else "Zoom change"
            logger.warning(
                "%s detected at frame %d — resetting all tracks.",
                label, self._frame_index,
            )
            self.reset()
            tracked = self._byte_track.update_with_detections(sv_dets)
            new_centers = self._extract_centers(tracked)

        self._apply_tracked_detections(tracked)
        self._mark_inactive(set(new_centers.keys()))
        self._update_ball(balls)

        self._prev_centers = new_centers
        self._prev_bbox_areas = self._extract_areas(tracked)

        active = self.get_all_active_tracks()
        logger.debug(
            "Frame %d: %d active player tracks, ball=%s.",
            self._frame_index,
            sum(1 for t in active if t.track_id != BALL_TRACK_ID),
            "active" if self._ball_track and self._ball_track.is_active else "lost",
        )
        return active

    def get_all_active_tracks(self) -> list[TrackedPlayer]:
        """Return every track that is currently active.

        The ball track (``track_id = -1``) is included when it is
        active.
        """
        result = [tp for tp in self._tracks.values() if tp.is_active]
        if self._ball_track is not None and self._ball_track.is_active:
            result.append(self._ball_track)
        return result

    def get_track(self, track_id: int) -> TrackedPlayer | None:
        """Look up a single track by ID.

        Args:
            track_id: The persistent tracker ID.  Use ``-1`` for the
                      football.

        Returns:
            The :class:`TrackedPlayer`, or ``None`` if unknown.
        """
        if track_id == BALL_TRACK_ID:
            return self._ball_track
        return self._tracks.get(track_id)

    def reset(self) -> None:
        """Clear all tracks and internal state (e.g. after a scene cut)."""
        self._byte_track.reset()
        self._tracks.clear()
        self._ball_track = None
        self._prev_centers.clear()
        self._prev_bbox_areas.clear()
        self._frame_index = 0
        logger.info("Tracker state fully reset.")

    # ------------------------------------------------------------------
    # ByteTrack integration
    # ------------------------------------------------------------------

    def _apply_tracked_detections(self, tracked: sv.Detections) -> None:
        """Create or update :class:`TrackedPlayer` entries from ByteTrack output."""
        if tracked.tracker_id is None or len(tracked) == 0:
            return

        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            x1, y1, x2, y2 = tracked.xyxy[i]
            bbox = (float(x1), float(y1), float(x2), float(y2))
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

            if tid in self._tracks:
                tp = self._tracks[tid]
                tp.bbox = bbox
                tp.confidence = conf
                tp.center = center
                tp.position_history.append(center)
                tp.velocity = self._compute_velocity(tp.position_history)
                tp.is_active = True
            else:
                history: deque[tuple[float, float]] = deque(maxlen=HISTORY_MAXLEN)
                history.append(center)
                self._tracks[tid] = TrackedPlayer(
                    track_id=tid,
                    bbox=bbox,
                    confidence=conf,
                    center=center,
                    velocity=(0.0, 0.0),
                    position_history=history,
                    is_active=True,
                )

    def _mark_inactive(self, active_ids: set[int]) -> None:
        """Set ``is_active = False`` for tracks not in *active_ids*."""
        for tid, tp in self._tracks.items():
            if tid not in active_ids:
                tp.is_active = False

    # ------------------------------------------------------------------
    # Ball tracking
    # ------------------------------------------------------------------

    def _update_ball(self, balls: list[Detection]) -> None:
        """Track the football as a single special track (``track_id = -1``).

        Takes the highest-confidence ball detection each frame.
        """
        if not balls:
            if self._ball_track is not None:
                self._ball_track.is_active = False
            return

        best = max(balls, key=lambda d: d.confidence)
        cx = (best.bbox[0] + best.bbox[2]) / 2.0
        cy = (best.bbox[1] + best.bbox[3]) / 2.0
        center = (cx, cy)

        if self._ball_track is None:
            history: deque[tuple[float, float]] = deque(maxlen=HISTORY_MAXLEN)
            history.append(center)
            self._ball_track = TrackedPlayer(
                track_id=BALL_TRACK_ID,
                bbox=best.bbox,
                confidence=best.confidence,
                center=center,
                velocity=(0.0, 0.0),
                position_history=history,
                is_active=True,
            )
        else:
            bt = self._ball_track
            bt.bbox = best.bbox
            bt.confidence = best.confidence
            bt.center = center
            bt.position_history.append(center)
            bt.velocity = self._compute_velocity(bt.position_history)
            bt.is_active = True

    # ------------------------------------------------------------------
    # Camera-cut detection
    # ------------------------------------------------------------------

    def _is_camera_cut(
        self,
        new_centers: dict[int, tuple[float, float]],
        frame_shape: tuple[int, ...],
    ) -> bool:
        """Heuristic: if most continuing tracks jumped a large distance it is a cut.

        A "large distance" is :data:`CAMERA_CUT_DISPLACEMENT_RATIO` of the
        frame diagonal.  A cut is declared when at least
        :data:`CAMERA_CUT_TRACK_FRACTION` of matched tracks exceed that
        threshold.
        """
        if not self._prev_centers or not new_centers:
            return False

        matched_ids = set(self._prev_centers) & set(new_centers)
        if len(matched_ids) < 3:
            return False

        h, w = frame_shape[0], frame_shape[1]
        diagonal = math.hypot(h, w)
        threshold = CAMERA_CUT_DISPLACEMENT_RATIO * diagonal

        displacements: list[float] = []
        for tid in matched_ids:
            ox, oy = self._prev_centers[tid]
            nx, ny = new_centers[tid]
            displacements.append(math.hypot(nx - ox, ny - oy))

        large_count = sum(1 for d in displacements if d > threshold)
        fraction = large_count / len(displacements)
        return fraction >= CAMERA_CUT_TRACK_FRACTION

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_velocity(
        history: deque[tuple[float, float]],
    ) -> tuple[float, float]:
        """Rolling-average velocity over the last :data:`VELOCITY_WINDOW` positions."""
        if len(history) < 2:
            return (0.0, 0.0)
        n = min(VELOCITY_WINDOW, len(history))
        oldest = history[-n]
        newest = history[-1]
        span = n - 1
        return (
            (newest[0] - oldest[0]) / span,
            (newest[1] - oldest[1]) / span,
        )

    @staticmethod
    def _detections_to_sv(detections: list[Detection]) -> sv.Detections:
        """Convert a list of :class:`Detection` to :class:`sv.Detections`."""
        if not detections:
            return sv.Detections.empty()

        xyxy = np.array([d.bbox for d in detections], dtype=np.float32)
        confidence = np.array([d.confidence for d in detections], dtype=np.float32)
        class_id = np.array([d.class_id for d in detections], dtype=int)
        return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)

    @staticmethod
    def _extract_centers(tracked: sv.Detections) -> dict[int, tuple[float, float]]:
        """Map ``track_id → centre`` for every tracked detection."""
        centers: dict[int, tuple[float, float]] = {}
        if tracked.tracker_id is None or len(tracked) == 0:
            return centers
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            x1, y1, x2, y2 = tracked.xyxy[i]
            centers[tid] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return centers

    @staticmethod
    def _extract_areas(tracked: sv.Detections) -> dict[int, float]:
        """Map ``track_id → bbox area`` for every tracked detection."""
        areas: dict[int, float] = {}
        if tracked.tracker_id is None or len(tracked) == 0:
            return areas
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            x1, y1, x2, y2 = tracked.xyxy[i]
            areas[tid] = float((x2 - x1) * (y2 - y1))
        return areas

    def _is_zoom_change(self, tracked: sv.Detections) -> bool:
        """Detect sudden camera zoom by checking bbox area ratios.

        If most continuing tracks have their bbox area change by more
        than ``config.zoom_change_ratio`` simultaneously, a zoom event
        is declared.
        """
        if not self._prev_bbox_areas:
            return False
        new_areas = self._extract_areas(tracked)
        matched = set(self._prev_bbox_areas) & set(new_areas)
        min_tracks = getattr(self.config, "zoom_change_min_tracks", 5)
        if len(matched) < min_tracks:
            return False

        ratio_thresh = getattr(self.config, "zoom_change_ratio", _ZOOM_CHANGE_RATIO_DEFAULT)
        big_changes = 0
        for tid in matched:
            old_a = self._prev_bbox_areas[tid]
            new_a = new_areas[tid]
            if old_a < 1.0:
                continue
            ratio = abs(new_a - old_a) / old_a
            if ratio > ratio_thresh:
                big_changes += 1

        fraction = big_changes / len(matched)
        return fraction >= CAMERA_CUT_TRACK_FRACTION
