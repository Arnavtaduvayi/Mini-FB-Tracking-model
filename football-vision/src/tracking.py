"""Multi-object tracking with persistent IDs.

Receives per-frame :class:`~src.detection.Detection` lists and associates
them across time using ByteTrack (via the *supervision* library) to produce
stable :class:`TrackedPlayer` objects that persist through occlusions and
brief disappearances.  The football is tracked separately as a special
track with ``track_id = -1``.

Enhanced features:
* **Appearance model** — HSV histogram descriptors for re-identification.
* **Track recovery** — lost tracks are kept in a buffer and can be
  revived when a new unmatched detection appears nearby with similar
  appearance.
* **Camera motion compensation** — sparse optical flow + affine warp to
  stabilise predicted positions during pans / zooms.
* **Duplicate merging** — periodically merges tracks that are
  suspiciously close for many consecutive frames.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
import supervision as sv

from src.appearance import AppearanceModel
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

_RECOVERY_POSITION_RADIUS: float = 100.0
_RECOVERY_APPEARANCE_THRESHOLD: float = 0.5
_MERGE_CHECK_INTERVAL: int = 60
_MERGE_APPEARANCE_THRESHOLD: float = 0.6

_LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)
_FEATURE_PARAMS = dict(
    maxCorners=200,
    qualityLevel=0.01,
    minDistance=30,
    blockSize=7,
)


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


@dataclass
class _LostTrack:
    """Snapshot of a track at the moment it was lost."""

    track_id: int
    last_center: tuple[float, float]
    velocity: tuple[float, float]
    lost_at_frame: int
    bbox: tuple[float, float, float, float]


class PlayerTracker:
    """Assign persistent IDs to detected players across frames.

    Uses :class:`supervision.ByteTrack` for data-association and adds
    velocity estimation, position history, appearance-based recovery,
    camera-motion compensation, and duplicate merging on top.

    Parameters:
        config: Pipeline configuration.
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

        # Appearance model
        self._appearance = AppearanceModel()

        # Lost-track recovery
        self._lost_pool: dict[int, _LostTrack] = {}
        self._lost_buffer = getattr(config, "lost_track_buffer", 60)
        self._appearance_weight = getattr(config, "appearance_weight", 0.3)

        # Camera motion compensation
        self._use_camera_comp = getattr(config, "use_camera_compensation", True)
        self._prev_gray: np.ndarray | None = None

        # Duplicate merging
        self._merge_dist = getattr(config, "merge_distance_px", 20.0)
        self._merge_dur = getattr(config, "merge_duration_frames", 10)
        self._proximity_counts: dict[tuple[int, int], int] = {}

        # ByteTrack ID → our ID mapping for recovery
        self._bt_to_our: dict[int, int] = {}

        logger.info(
            "PlayerTracker initialised (lost_track_buffer=%d, "
            "appearance_weight=%.2f, camera_comp=%s, merge_dist=%.0f).",
            self._lost_buffer,
            self._appearance_weight,
            self._use_camera_comp,
            self._merge_dist,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        persons: list[Detection],
        balls: list[Detection],
        frame_shape: tuple[int, ...] | None = None,
        frame: np.ndarray | None = None,
    ) -> list[TrackedPlayer]:
        """Feed one frame's detections and return all active tracks.

        Args:
            persons:     Person detections for this frame.
            balls:       Sports-ball detections for this frame.
            frame_shape: ``(H, W, …)`` of the current frame.  Required
                         for camera-cut detection; pass ``None`` to skip
                         that check.
            frame:       The raw BGR frame, needed for appearance
                         descriptors and optical flow.  ``None`` disables
                         those features for this call.

        Returns:
            Every :class:`TrackedPlayer` whose ``is_active`` flag is
            ``True``, including the ball track when visible.
        """
        self._frame_index += 1

        # ── Camera motion compensation ────────────────────────────
        affine = None
        if frame is not None and self._use_camera_comp:
            affine = self._estimate_camera_motion(frame)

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

        # ── Apply tracked detections ──────────────────────────────
        bt_active_ids = self._apply_tracked_detections(tracked, frame, affine)
        self._mark_inactive(bt_active_ids)
        self._update_ball(balls)

        # ── Recover lost tracks ───────────────────────────────────
        if frame is not None:
            self._attempt_recovery(persons, tracked, frame)

        # ── Expire stale lost tracks ──────────────────────────────
        self._expire_lost_tracks()

        # ── Duplicate merging ─────────────────────────────────────
        if self._frame_index % _MERGE_CHECK_INTERVAL == 0:
            self._merge_duplicates()

        self._prev_centers = new_centers
        self._prev_bbox_areas = self._extract_areas(tracked)

        active = self.get_all_active_tracks()
        logger.debug(
            "Frame %d: %d active player tracks, ball=%s, lost_pool=%d.",
            self._frame_index,
            sum(1 for t in active if t.track_id != BALL_TRACK_ID),
            "active" if self._ball_track and self._ball_track.is_active else "lost",
            len(self._lost_pool),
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
        self._appearance.clear()
        self._lost_pool.clear()
        self._prev_gray = None
        self._proximity_counts.clear()
        self._bt_to_our.clear()
        logger.info("Tracker state fully reset.")

    # ------------------------------------------------------------------
    # ByteTrack integration
    # ------------------------------------------------------------------

    def _apply_tracked_detections(
        self,
        tracked: sv.Detections,
        frame: np.ndarray | None,
        affine: np.ndarray | None,
    ) -> set[int]:
        """Create or update :class:`TrackedPlayer` entries from ByteTrack output.

        Returns the set of active track IDs seen this frame.
        """
        active_ids: set[int] = set()
        if tracked.tracker_id is None or len(tracked) == 0:
            return active_ids

        for i in range(len(tracked)):
            bt_id = int(tracked.tracker_id[i])
            tid = self._bt_to_our.get(bt_id, bt_id)

            x1, y1, x2, y2 = tracked.xyxy[i]
            bbox = (float(x1), float(y1), float(x2), float(y2))
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

            active_ids.add(tid)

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

            if frame is not None:
                self._appearance.update(tid, frame, bbox)

        return active_ids

    def _mark_inactive(self, active_ids: set[int]) -> None:
        """Set ``is_active = False`` for tracks not in *active_ids*.

        Newly-lost tracks are moved to the lost-track pool for possible
        recovery.
        """
        for tid, tp in list(self._tracks.items()):
            if tid not in active_ids:
                if tp.is_active:
                    self._lost_pool[tid] = _LostTrack(
                        track_id=tid,
                        last_center=tp.center,
                        velocity=tp.velocity,
                        lost_at_frame=self._frame_index,
                        bbox=tp.bbox,
                    )
                tp.is_active = False

    # ------------------------------------------------------------------
    # Track recovery
    # ------------------------------------------------------------------

    def _attempt_recovery(
        self,
        persons: list[Detection],
        tracked: sv.Detections,
        frame: np.ndarray,
    ) -> None:
        """Try to revive lost tracks using unmatched detections.

        A detection is "unmatched" if its centre doesn't fall inside any
        active ByteTrack bounding box.
        """
        if not self._lost_pool or not persons:
            return

        matched_bboxes: list[tuple[float, float, float, float]] = []
        if tracked.tracker_id is not None and len(tracked) > 0:
            for i in range(len(tracked)):
                matched_bboxes.append(tuple(tracked.xyxy[i].tolist()))

        for det in persons:
            cx = (det.bbox[0] + det.bbox[2]) / 2.0
            cy = (det.bbox[1] + det.bbox[3]) / 2.0

            already_matched = False
            for bx1, by1, bx2, by2 in matched_bboxes:
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    already_matched = True
                    break
            if already_matched:
                continue

            det_desc = self._appearance.compute_raw_descriptor(frame, det.bbox)

            best_tid: int | None = None
            best_score: float = -1.0

            for tid, lt in self._lost_pool.items():
                dt = self._frame_index - lt.lost_at_frame
                pred_x = lt.last_center[0] + lt.velocity[0] * dt
                pred_y = lt.last_center[1] + lt.velocity[1] * dt
                dist = math.hypot(cx - pred_x, cy - pred_y)

                if dist > _RECOVERY_POSITION_RADIUS:
                    continue

                if det_desc is not None:
                    app_sim = self._appearance.similarity_to_descriptor(
                        tid, det_desc,
                    )
                else:
                    app_sim = 0.0

                if app_sim < _RECOVERY_APPEARANCE_THRESHOLD:
                    continue

                position_score = 1.0 - (dist / _RECOVERY_POSITION_RADIUS)
                combined = (
                    (1.0 - self._appearance_weight) * position_score
                    + self._appearance_weight * app_sim
                )
                if combined > best_score:
                    best_score = combined
                    best_tid = tid

            if best_tid is not None:
                logger.info(
                    "Recovered lost track %d at frame %d (score=%.2f).",
                    best_tid, self._frame_index, best_score,
                )
                tp = self._tracks[best_tid]
                bbox = det.bbox
                center = (cx, cy)
                tp.bbox = bbox
                tp.confidence = det.confidence
                tp.center = center
                tp.position_history.append(center)
                tp.velocity = self._compute_velocity(tp.position_history)
                tp.is_active = True

                self._appearance.update(best_tid, frame, bbox)
                del self._lost_pool[best_tid]

    def _expire_lost_tracks(self) -> None:
        """Remove lost tracks that have exceeded the buffer window."""
        to_remove = [
            tid for tid, lt in self._lost_pool.items()
            if self._frame_index - lt.lost_at_frame > self._lost_buffer
        ]
        for tid in to_remove:
            del self._lost_pool[tid]
            self._appearance.remove(tid)

    # ------------------------------------------------------------------
    # Camera motion compensation
    # ------------------------------------------------------------------

    def _estimate_camera_motion(
        self, frame: np.ndarray,
    ) -> np.ndarray | None:
        """Estimate a 2×3 affine transform via sparse optical flow.

        Returns:
            The affine matrix, or ``None`` if insufficient features.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = gray
            return None

        prev_pts = cv2.goodFeaturesToTrack(
            self._prev_gray, **_FEATURE_PARAMS,
        )
        if prev_pts is None or len(prev_pts) < 4:
            self._prev_gray = gray
            return None

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, prev_pts, None, **_LK_PARAMS,
        )
        self._prev_gray = gray

        if next_pts is None or status is None:
            return None

        mask = status.ravel() == 1
        if mask.sum() < 4:
            return None

        src = prev_pts[mask].reshape(-1, 2)
        dst = next_pts[mask].reshape(-1, 2)

        affine, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        )

        if affine is None:
            return None

        # Compensate predicted positions for all active tracks
        for tp in self._tracks.values():
            if not tp.is_active:
                continue
            pt = np.array([[tp.center[0], tp.center[1]]], dtype=np.float64)
            pt_h = np.hstack([pt, np.ones((1, 1))])
            warped = (affine @ pt_h.T).T
            tp.center = (float(warped[0, 0]), float(warped[0, 1]))

        return affine

    # ------------------------------------------------------------------
    # Duplicate merging
    # ------------------------------------------------------------------

    def _merge_duplicates(self) -> None:
        """Merge two active tracks that have been near each other too long."""
        active = [
            tp for tp in self._tracks.values()
            if tp.is_active and tp.track_id != BALL_TRACK_ID
        ]
        if len(active) < 2:
            self._proximity_counts.clear()
            return

        current_pairs: set[tuple[int, int]] = set()
        for i, a in enumerate(active):
            for b in active[i + 1:]:
                dist = math.hypot(
                    a.center[0] - b.center[0],
                    a.center[1] - b.center[1],
                )
                if dist > self._merge_dist:
                    continue

                pair = (min(a.track_id, b.track_id),
                        max(a.track_id, b.track_id))
                current_pairs.add(pair)
                self._proximity_counts[pair] = (
                    self._proximity_counts.get(pair, 0) + _MERGE_CHECK_INTERVAL
                )

        stale = set(self._proximity_counts) - current_pairs
        for pair in stale:
            del self._proximity_counts[pair]

        for pair, count in list(self._proximity_counts.items()):
            if count < self._merge_dur:
                continue

            tid_keep, tid_remove = pair
            app_sim = self._appearance.similarity(tid_keep, tid_remove)
            if app_sim < _MERGE_APPEARANCE_THRESHOLD:
                continue

            logger.info(
                "Merging duplicate track %d into %d (proximity=%d frames, "
                "appearance=%.2f).",
                tid_remove, tid_keep, count, app_sim,
            )

            if tid_remove in self._tracks:
                self._tracks[tid_remove].is_active = False
                del self._tracks[tid_remove]
            self._appearance.remove(tid_remove)
            self._proximity_counts.pop(pair, None)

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
