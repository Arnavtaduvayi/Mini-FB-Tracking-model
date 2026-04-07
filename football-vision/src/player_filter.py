"""Post-detection filters to remove non-player detections.

Four filters are applied in order:

1. **ROI polygon** — discard detections whose centre falls outside a
   user-defined field polygon (loaded from ``roi.json``).
2. **Bounding-box size** — reject detections much smaller or larger than
   the running median bbox area of confirmed players.
3. **Ground colour** — sample pixels below the detection's feet; reject
   if the ground is not predominantly grass-green.
4. **Motion consistency** — flag long-stationary tracks as "sideline"
   and hide them from annotation.

Each filter can be toggled independently via :class:`config.Config`.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.detection import Detection

if TYPE_CHECKING:
    from config import Config
    from src.tracking import TrackedPlayer

logger = logging.getLogger(__name__)

_WARMUP_FRAMES: int = 30
_GROUND_SAMPLE_HEIGHT: int = 10
_GRASS_MIN_FRACTION: float = 0.50

_DEFAULT_GRASS_H_LOW: int = 30
_DEFAULT_GRASS_H_HIGH: int = 85
_DEFAULT_GRASS_S_LOW: int = 40
_DEFAULT_GRASS_S_HIGH: int = 255
_DEFAULT_GRASS_V_LOW: int = 30
_DEFAULT_GRASS_V_HIGH: int = 255


class PlayerFilter:
    """Remove non-player detections using spatial, size, colour, and motion heuristics.

    Parameters:
        config: Pipeline configuration.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

        # FILTER 1 — ROI polygon
        self._roi_polygon: np.ndarray | None = None

        # FILTER 2 — size
        self._area_history: deque[float] = deque(maxlen=300)
        self._median_area: float | None = None
        self._frames_seen: int = 0

        # FILTER 4 — motion
        self._stationary_counts: dict[int, int] = {}
        self._sideline_ids: set[int] = set()

        logger.info(
            "PlayerFilter initialised (roi=%s, size=%s, ground=%s, motion=%s).",
            config.use_roi_filter,
            config.use_size_filter,
            config.use_ground_color_filter,
            config.use_motion_filter,
        )

    # ------------------------------------------------------------------
    # ROI management
    # ------------------------------------------------------------------

    def load_roi(self, path: str | Path | None = None) -> bool:
        """Load the field ROI polygon from a JSON file.

        Args:
            path: File path (defaults to ``roi.json``).

        Returns:
            ``True`` if the file was loaded successfully.
        """
        path = Path(path or "roi.json")
        if not path.exists():
            logger.debug("ROI file %s not found.", path)
            return False

        try:
            data = json.loads(path.read_text())
            pts = data["polygon"]
            self._roi_polygon = np.array(pts, dtype=np.float32)
            logger.info("Loaded ROI polygon (%d points) from %s.", len(pts), path)
            return True
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.error("Failed to parse ROI file %s: %s", path, exc)
            return False

    @property
    def has_roi(self) -> bool:
        """Whether an ROI polygon is loaded."""
        return self._roi_polygon is not None

    @property
    def sideline_ids(self) -> set[int]:
        """Track IDs currently flagged as sideline / non-player."""
        return set(self._sideline_ids)

    # ------------------------------------------------------------------
    # Main filter entry point
    # ------------------------------------------------------------------

    def filter_detections(
        self,
        persons: list[Detection],
        frame: np.ndarray,
    ) -> tuple[list[Detection], list[Detection]]:
        """Apply all enabled filters to a list of person detections.

        Args:
            persons: Raw person detections from the detector.
            frame:   Current BGR frame.

        Returns:
            ``(accepted, rejected)`` — two disjoint lists of detections.
        """
        self._frames_seen += 1
        accepted: list[Detection] = []
        rejected: list[Detection] = []

        for det in persons:
            reason = self._should_reject(det, frame)
            if reason is not None:
                logger.debug("Rejected det bbox=%s: %s", det.bbox, reason)
                rejected.append(det)
            else:
                accepted.append(det)
                area = self._bbox_area(det.bbox)
                self._area_history.append(area)

        if len(self._area_history) >= _WARMUP_FRAMES:
            self._median_area = statistics.median(self._area_history)

        return accepted, rejected

    def update_motion_filter(
        self,
        tracks: list[TrackedPlayer],
    ) -> None:
        """Update the motion filter state based on current tracked players.

        Call this once per frame after tracking, so the filter can
        observe which tracks are stationary.

        Args:
            tracks: Active tracked players for the current frame.
        """
        if not self.config.use_motion_filter:
            return

        threshold = self.config.stationary_threshold
        timeout = self.config.stationary_timeout_frames

        active_ids: set[int] = set()
        for tp in tracks:
            tid = tp.track_id
            active_ids.add(tid)
            speed = math.hypot(*tp.velocity)

            if speed < threshold:
                self._stationary_counts[tid] = self._stationary_counts.get(tid, 0) + 1
            else:
                self._stationary_counts[tid] = 0
                self._sideline_ids.discard(tid)

            if self._stationary_counts.get(tid, 0) >= timeout:
                if tid not in self._sideline_ids:
                    logger.debug("Track %d flagged as sideline (stationary %d frames).", tid, timeout)
                self._sideline_ids.add(tid)

        stale = set(self._stationary_counts) - active_ids
        for tid in stale:
            del self._stationary_counts[tid]
            self._sideline_ids.discard(tid)

    def is_sideline(self, track_id: int) -> bool:
        """Check whether a track is flagged as sideline / non-player."""
        return track_id in self._sideline_ids

    # ------------------------------------------------------------------
    # Per-detection filter logic
    # ------------------------------------------------------------------

    def _should_reject(
        self,
        det: Detection,
        frame: np.ndarray,
    ) -> str | None:
        """Return a rejection reason string, or ``None`` to accept."""
        cx = (det.bbox[0] + det.bbox[2]) / 2.0
        cy = (det.bbox[1] + det.bbox[3]) / 2.0

        # FILTER 1 — ROI
        if self.config.use_roi_filter and self._roi_polygon is not None:
            result = cv2.pointPolygonTest(
                self._roi_polygon, (cx, cy), measureDist=False,
            )
            if result < 0:
                return "outside_roi"

        # FILTER 2 — size
        if self.config.use_size_filter and self._median_area is not None:
            area = self._bbox_area(det.bbox)
            lo = self.config.min_bbox_area_ratio * self._median_area
            hi = self.config.max_bbox_area_ratio * self._median_area
            if area < lo or area > hi:
                return f"size_outlier (area={area:.0f}, median={self._median_area:.0f})"

        # FILTER 3 — ground colour
        if self.config.use_ground_color_filter:
            if not self._ground_is_grass(det.bbox, frame):
                return "non_grass_ground"

        return None

    # ------------------------------------------------------------------
    # Filter helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bbox_area(bbox: tuple[float, float, float, float]) -> float:
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

    def _ground_is_grass(
        self,
        bbox: tuple[float, float, float, float],
        frame: np.ndarray,
    ) -> bool:
        """Sample pixels just below the bbox bottom edge and check for grass."""
        h, w = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        x2 = min(w, int(bbox[2]))
        y_top = min(h - 1, int(bbox[3]))
        y_bot = min(h, y_top + _GROUND_SAMPLE_HEIGHT)

        if x2 <= x1 or y_bot <= y_top:
            return True

        strip = frame[y_top:y_bot, x1:x2]
        if strip.size == 0:
            return True

        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)

        cfg = self.config
        grass_lo = np.array([
            getattr(cfg, "grass_h_low", _DEFAULT_GRASS_H_LOW),
            getattr(cfg, "grass_s_low", _DEFAULT_GRASS_S_LOW),
            getattr(cfg, "grass_v_low", _DEFAULT_GRASS_V_LOW),
        ], dtype=np.uint8)
        grass_hi = np.array([
            getattr(cfg, "grass_h_high", _DEFAULT_GRASS_H_HIGH),
            getattr(cfg, "grass_s_high", _DEFAULT_GRASS_S_HIGH),
            getattr(cfg, "grass_v_high", _DEFAULT_GRASS_V_HIGH),
        ], dtype=np.uint8)

        mask = cv2.inRange(hsv, grass_lo, grass_hi)
        total = mask.size
        green_count = int(np.count_nonzero(mask))

        return (green_count / total) >= _GRASS_MIN_FRACTION if total > 0 else True

    # ------------------------------------------------------------------
    # Interactive ROI setup
    # ------------------------------------------------------------------

    @staticmethod
    def run_interactive_roi(
        video_path: str,
        output_json: str = "roi.json",
        max_points: int = 10,
    ) -> list[list[float]] | None:
        """Open the first frame and let the user click a field-boundary polygon.

        Args:
            video_path:  Path to the input video.
            output_json: Where to save the ROI polygon.
            max_points:  Maximum number of points to collect.

        Returns:
            List of ``[x, y]`` points, or ``None`` on failure.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[set-roi] Cannot open video: {video_path}")
            return None

        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print("[set-roi] Cannot read first frame.")
            return None

        display = frame.copy()
        clicked: list[tuple[int, int]] = []

        def _on_click(event: int, x: int, y: int, flags: int, param: object) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < max_points:
                clicked.append((x, y))
                cv2.circle(display, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(display, str(len(clicked)), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                if len(clicked) > 1:
                    cv2.line(display, clicked[-2], clicked[-1], (0, 255, 0), 2)
                cv2.imshow("Set ROI — click field boundary, then press any key", display)

        try:
            cv2.imshow("Set ROI — click field boundary, then press any key", display)
            cv2.setMouseCallback("Set ROI — click field boundary, then press any key", _on_click)
            print(f"[set-roi] Click up to {max_points} points around the field boundary, "
                  "then press any key.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("[set-roi] cv2.imshow unavailable — install opencv-python "
                  "(not headless) for interactive ROI setup.")
            return None

        if len(clicked) < 3:
            print(f"[set-roi] Need at least 3 points, got {len(clicked)}.")
            return None

        polygon = [[float(x), float(y)] for x, y in clicked]
        data = {
            "polygon": polygon,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        Path(output_json).write_text(json.dumps(data, indent=2))
        print(f"[set-roi] Saved {len(polygon)} points to {output_json}")
        return polygon
