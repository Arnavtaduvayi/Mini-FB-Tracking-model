"""Classify what each tracked player is doing.

Two-tier system:

**TIER 1** — pure heuristics (always active).  Uses velocity magnitude,
acceleration, direction change, and ball proximity derived from tracking
data alone.  Zero additional compute cost.

**TIER 2** — optional pose-based refinement (requires GPU and
``config.use_pose_estimation = True``).  Runs YOLOv8-pose on each frame,
matches keypoints to tracked players, and detects football-specific
actions like *blocking*, *throwing*, *catching*, and *fallen*.

.. note::

   TIER 1 speed thresholds are expressed in **pixels / frame** and must
   be tuned per camera angle, zoom level, and resolution.  Use
   :meth:`ActionClassifier.calibrate` on a short clip to obtain sensible
   starting values.
"""

from __future__ import annotations

import logging
import math
import statistics
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.tracking import BALL_TRACK_ID, TrackedPlayer

if TYPE_CHECKING:
    from config import Config

logger = logging.getLogger(__name__)

# ── COCO pose keypoint indices ────────────────────────────────────────

_KP_LEFT_SHOULDER = 5
_KP_RIGHT_SHOULDER = 6
_KP_LEFT_ELBOW = 7
_KP_RIGHT_ELBOW = 8
_KP_LEFT_WRIST = 9
_KP_RIGHT_WRIST = 10
_KP_LEFT_HIP = 11
_KP_RIGHT_HIP = 12
_KP_CONF_THRESHOLD = 0.5

_YARDS_PER_MILE = 1760.0
_SECONDS_PER_HOUR = 3600.0

# Minimum number of positions before any classification is attempted.
_MIN_HISTORY = 3


# ── Data classes ──────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class PlayerAction:
    """Result of classifying a single player's action.

    Attributes:
        primary_action:       Most-likely action label.
        confidence:           Classifier confidence in ``[0, 1]``.
        secondary_action:     Runner-up action (e.g. the speed-based label
                              when a special action is primary).
        speed_mph:            Estimated speed in MPH, or ``None`` when no
                              pixel-to-yard calibration is available.
        is_near_ball:         ``True`` when the player is within
                              ``config.near_ball_distance_px`` of the ball.
        distance_to_ball_yards: Distance to the ball in yards, or ``None``
                              when no calibration is available.
    """

    primary_action: str
    confidence: float
    secondary_action: str | None = None
    speed_mph: float | None = None
    is_near_ball: bool = False
    distance_to_ball_yards: float | None = None


# ── Classifier ────────────────────────────────────────────────────────

class ActionClassifier:
    """Per-player action classification (TIER 1 heuristics + optional TIER 2 pose).

    Parameters:
        config: Pipeline configuration.
    """

    TIER1_ACTIONS: list[str] = [
        "stationary",
        "walking",
        "jogging",
        "sprinting",
        "backpedaling",
        "cutting",
        "converging_on_ball",
    ]

    TIER2_ACTIONS: list[str] = [
        "blocking",
        "throwing",
        "catching",
        "fallen",
    ]

    def __init__(self, config: Config) -> None:
        self.config = config
        self._pose_model = None
        self._pose_available = False

        if config.use_pose_estimation and config.device != "cpu":
            self._load_pose_model()

        logger.info(
            "ActionClassifier initialised (window=%d, pose=%s).",
            config.action_window_frames,
            "enabled" if self._pose_available else "disabled",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(
        self,
        tracks: list[TrackedPlayer],
        ball_track: TrackedPlayer | None = None,
        frame: np.ndarray | None = None,
        pixels_per_yard: float | None = None,
    ) -> dict[int, PlayerAction]:
        """Classify the current action for every active player track.

        Args:
            tracks:           Active tracked players.
            ball_track:       The ball track (``track_id = -1``), or
                              ``None`` if the ball is not visible.
            frame:            Current BGR frame.  Required only when
                              TIER 2 pose estimation is enabled.
            pixels_per_yard:  Pixels-per-yard ratio from field mapping.
                              When provided, ``speed_mph`` and
                              ``distance_to_ball_yards`` are populated.

        Returns:
            ``{track_id: PlayerAction}`` for every active player.
        """
        player_tracks = [
            t for t in tracks if t.track_id != BALL_TRACK_ID and t.is_active
        ]

        pose_map: dict[int, np.ndarray] = {}
        if self._pose_available and frame is not None:
            pose_map = self._run_pose(frame, player_tracks)

        results: dict[int, PlayerAction] = {}
        for tp in player_tracks:
            action = self._classify_single(
                tp, ball_track, pose_map.get(tp.track_id), pixels_per_yard
            )
            results[tp.track_id] = action

        return results

    # ------------------------------------------------------------------
    # Calibration helper
    # ------------------------------------------------------------------

    @staticmethod
    def calibrate(
        speed_samples: list[float],
        fps: float = 30.0,
    ) -> dict[str, float]:
        """Print speed statistics and suggest threshold starting values.

        Run the tracker for ~5 seconds, collect per-frame speeds for all
        players, then call this method.

        Args:
            speed_samples: Flat list of per-frame speeds in px/frame for
                           all players combined.
            fps:           Video frame rate.

        Returns:
            ``{"stationary": …, "walking_max": …, "jogging_max": …}``
            with suggested thresholds.
        """
        if not speed_samples:
            print("[calibrate] No speed samples provided.")
            return {}

        samples = sorted(speed_samples)
        n = len(samples)

        p10 = samples[int(n * 0.10)]
        p25 = samples[int(n * 0.25)]
        p50 = samples[int(n * 0.50)]
        p75 = samples[int(n * 0.75)]
        p90 = samples[int(n * 0.90)]
        mean = statistics.mean(samples)

        print(f"[calibrate] {n} speed samples @ {fps} fps")
        print(f"  min={samples[0]:.2f}  p10={p10:.2f}  p25={p25:.2f}  "
              f"median={p50:.2f}  p75={p75:.2f}  p90={p90:.2f}  max={samples[-1]:.2f}  "
              f"mean={mean:.2f}")

        suggested = {
            "stationary": round(p10, 2),
            "walking_max": round(p25, 2),
            "jogging_max": round(p75, 2),
        }

        print(f"  Suggested thresholds (px/frame):")
        print(f"    speed_stationary  = {suggested['stationary']}")
        print(f"    speed_walking_max = {suggested['walking_max']}")
        print(f"    speed_jogging_max = {suggested['jogging_max']}")
        print(f"    (sprinting = above jogging_max)")

        return suggested

    # ------------------------------------------------------------------
    # TIER 1 — pure heuristics
    # ------------------------------------------------------------------

    def _classify_single(
        self,
        track: TrackedPlayer,
        ball_track: TrackedPlayer | None,
        keypoints: np.ndarray | None,
        pixels_per_yard: float | None,
    ) -> PlayerAction:
        """Full classification pipeline for one player."""
        positions = list(track.position_history)
        if len(positions) < _MIN_HISTORY:
            return PlayerAction(primary_action="unknown", confidence=0.3)

        window = self.config.action_window_frames
        recent = positions[-window:]

        velocities = [
            (recent[i + 1][0] - recent[i][0], recent[i + 1][1] - recent[i][1])
            for i in range(len(recent) - 1)
        ]
        speeds = [math.hypot(vx, vy) for vx, vy in velocities]
        avg_speed = statistics.mean(speeds) if speeds else 0.0

        # --- speed-based label ---
        speed_action, speed_conf = self._label_by_speed(avg_speed)

        # --- special actions (may override) ---
        primary = speed_action
        confidence = speed_conf
        secondary: str | None = None

        # Backpedaling checked first — a full reversal is more specific
        # than a generic direction change.
        is_backpedal, bp_conf = self._detect_backpedaling(positions)
        if is_backpedal:
            secondary = speed_action
            primary = "backpedaling"
            confidence = bp_conf

        if primary != "backpedaling":
            is_cutting, cut_conf = self._detect_cutting(velocities, speeds)
            if is_cutting:
                secondary = speed_action
                primary = "cutting"
                confidence = cut_conf

        # --- ball proximity ---
        is_near, dist_px = self._ball_proximity(track, ball_track)
        is_converging = self._ball_converging(track, ball_track)

        if is_converging and not is_cutting:
            secondary = primary
            primary = "converging_on_ball"
            confidence = 0.75

        # --- TIER 2 pose override ---
        if keypoints is not None:
            pose_action, pose_conf = self._tier2_from_keypoints(
                keypoints, track.bbox
            )
            if pose_action is not None and pose_conf > confidence:
                secondary = primary
                primary = pose_action
                confidence = pose_conf

        # --- unit conversions ---
        speed_mph: float | None = None
        dist_yards: float | None = None
        if pixels_per_yard is not None and pixels_per_yard > 0:
            speed_yps = (avg_speed * self.config.video_fps) / pixels_per_yard
            speed_mph = speed_yps * _SECONDS_PER_HOUR / _YARDS_PER_MILE
            if dist_px is not None:
                dist_yards = dist_px / pixels_per_yard

        return PlayerAction(
            primary_action=primary,
            confidence=round(confidence, 2),
            secondary_action=secondary,
            speed_mph=round(speed_mph, 1) if speed_mph is not None else None,
            is_near_ball=is_near,
            distance_to_ball_yards=(
                round(dist_yards, 1) if dist_yards is not None else None
            ),
        )

    def _label_by_speed(self, speed: float) -> tuple[str, float]:
        """Map average speed to a locomotion label."""
        cfg = self.config
        if speed < cfg.speed_stationary:
            return "stationary", 0.90
        if speed < cfg.speed_walking_max:
            return "walking", 0.85
        if speed < cfg.speed_jogging_max:
            return "jogging", 0.85
        return "sprinting", 0.85

    def _detect_cutting(
        self,
        velocities: list[tuple[float, float]],
        speeds: list[float],
    ) -> tuple[bool, float]:
        """Detect a sharp direction change while moving fast."""
        if len(velocities) < 2:
            return False, 0.0

        threshold_deg = self.config.cutting_angle_deg
        min_speed = self.config.cutting_min_speed

        max_angle = 0.0
        for i in range(1, len(velocities)):
            if speeds[i - 1] < min_speed or speeds[i] < min_speed:
                continue
            angle = self._angle_between(velocities[i - 1], velocities[i])
            max_angle = max(max_angle, angle)

        if max_angle >= threshold_deg:
            conf = min(0.90, 0.60 + (max_angle - threshold_deg) / 120.0)
            return True, conf
        return False, 0.0

    def _detect_backpedaling(
        self, positions: list[tuple[float, float]]
    ) -> tuple[bool, float]:
        """Detect motion roughly opposite to the dominant travel direction.

        The "dominant direction" is established from the first half of
        the history so that the comparison remains valid even after the
        player has reversed past the starting point.
        """
        if len(positions) < 15:
            return False, 0.0

        mid = len(positions) // 2
        early_dx = positions[mid][0] - positions[0][0]
        early_dy = positions[mid][1] - positions[0][1]
        early_mag = math.hypot(early_dx, early_dy)

        short = positions[-5:]
        short_dx = short[-1][0] - short[0][0]
        short_dy = short[-1][1] - short[0][1]
        short_mag = math.hypot(short_dx, short_dy)

        if early_mag < 3.0 or short_mag < 2.0:
            return False, 0.0

        angle = self._angle_between((early_dx, early_dy), (short_dx, short_dy))
        if angle >= self.config.backpedal_angle_deg:
            conf = min(0.85, 0.55 + (angle - self.config.backpedal_angle_deg) / 60.0)
            return True, conf
        return False, 0.0

    # ------------------------------------------------------------------
    # Ball proximity
    # ------------------------------------------------------------------

    def _ball_proximity(
        self,
        track: TrackedPlayer,
        ball_track: TrackedPlayer | None,
    ) -> tuple[bool, float | None]:
        """Check if the player is near the ball.

        Returns:
            ``(is_near, distance_px)`` — distance is ``None`` when the
            ball is not visible.
        """
        if ball_track is None or not ball_track.is_active:
            return False, None

        dist = math.hypot(
            track.center[0] - ball_track.center[0],
            track.center[1] - ball_track.center[1],
        )
        return dist < self.config.near_ball_distance_px, dist

    def _ball_converging(
        self,
        track: TrackedPlayer,
        ball_track: TrackedPlayer | None,
    ) -> bool:
        """``True`` when the player–ball distance is shrinking rapidly.

        Compares the distance 5 frames ago to the current distance; a
        drop of > 30 % counts as converging.
        """
        if ball_track is None or not ball_track.is_active:
            return False

        t_hist = list(track.position_history)
        b_hist = list(ball_track.position_history)
        if len(t_hist) < 6 or len(b_hist) < 6:
            return False

        dist_now = math.hypot(
            t_hist[-1][0] - b_hist[-1][0],
            t_hist[-1][1] - b_hist[-1][1],
        )
        dist_old = math.hypot(
            t_hist[-6][0] - b_hist[-6][0],
            t_hist[-6][1] - b_hist[-6][1],
        )
        if dist_old < 1.0:
            return False
        return (dist_old - dist_now) / dist_old > 0.30

    # ------------------------------------------------------------------
    # TIER 2 — pose-based classification
    # ------------------------------------------------------------------

    def _load_pose_model(self) -> None:
        """Load YOLOv8-pose. Falls back silently on failure."""
        try:
            from ultralytics import YOLO

            self._pose_model = YOLO(self.config.pose_model_path)
            self._pose_model.to(self.config.device)
            self._pose_available = True
            logger.info("Pose model '%s' loaded.", self.config.pose_model_path)
        except Exception:
            logger.warning(
                "Could not load pose model '%s' — TIER 2 disabled.",
                self.config.pose_model_path,
                exc_info=True,
            )
            self._pose_available = False

    def _run_pose(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPlayer],
    ) -> dict[int, np.ndarray]:
        """Run pose inference and match keypoints to tracked players.

        Returns:
            ``{track_id: keypoints}`` where keypoints is ``(17, 3)``
            with columns ``[x, y, confidence]``.
        """
        results = self._pose_model.predict(
            source=frame,
            conf=self.config.confidence_threshold,
            verbose=False,
        )

        if not results or results[0].keypoints is None:
            return {}

        kps_xy = results[0].keypoints.xy.cpu().numpy()     # (N, 17, 2)
        kps_cf = results[0].keypoints.conf.cpu().numpy()    # (N, 17)
        det_xyxy = results[0].boxes.xyxy.cpu().numpy()      # (N, 4)

        pose_map: dict[int, np.ndarray] = {}
        for tp in tracks:
            best_iou = 0.0
            best_idx = -1
            for j in range(len(det_xyxy)):
                iou = self._iou(tp.bbox, tuple(det_xyxy[j]))
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            if best_idx >= 0 and best_iou > 0.3:
                kp = np.concatenate(
                    [kps_xy[best_idx], kps_cf[best_idx, :, None]], axis=1
                )
                pose_map[tp.track_id] = kp

        return pose_map

    def _tier2_from_keypoints(
        self,
        kp: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> tuple[str | None, float]:
        """Derive a football action from COCO pose keypoints.

        Args:
            kp:   ``(17, 3)`` array ``[x, y, conf]``.
            bbox: Player bounding box.

        Returns:
            ``(action, confidence)`` or ``(None, 0.0)`` if no pose
            action is detected.
        """
        bbox_h = bbox[3] - bbox[1]
        if bbox_h < 10:
            return None, 0.0

        def _kp_valid(idx: int) -> bool:
            return float(kp[idx, 2]) >= _KP_CONF_THRESHOLD

        # ── fallen / down ────────────────────────────────────────────
        if (
            _kp_valid(_KP_LEFT_SHOULDER)
            and _kp_valid(_KP_RIGHT_SHOULDER)
            and _kp_valid(_KP_LEFT_HIP)
            and _kp_valid(_KP_RIGHT_HIP)
        ):
            mean_shoulder_y = (kp[_KP_LEFT_SHOULDER, 1] + kp[_KP_RIGHT_SHOULDER, 1]) / 2
            mean_hip_y = (kp[_KP_LEFT_HIP, 1] + kp[_KP_RIGHT_HIP, 1]) / 2
            torso_vertical = abs(mean_shoulder_y - mean_hip_y) / bbox_h
            if torso_vertical < 0.12:
                return "fallen", 0.80

        # ── throwing ─────────────────────────────────────────────────
        if _kp_valid(_KP_LEFT_SHOULDER) and _kp_valid(_KP_RIGHT_SHOULDER):
            mean_sh_y = (kp[_KP_LEFT_SHOULDER, 1] + kp[_KP_RIGHT_SHOULDER, 1]) / 2
            for wrist_idx in (_KP_LEFT_WRIST, _KP_RIGHT_WRIST):
                if _kp_valid(wrist_idx) and kp[wrist_idx, 1] < mean_sh_y - bbox_h * 0.15:
                    return "throwing", 0.65

        # ── catching ─────────────────────────────────────────────────
        if (
            _kp_valid(_KP_LEFT_WRIST)
            and _kp_valid(_KP_RIGHT_WRIST)
            and _kp_valid(_KP_LEFT_SHOULDER)
            and _kp_valid(_KP_RIGHT_SHOULDER)
        ):
            mean_sh_y = (kp[_KP_LEFT_SHOULDER, 1] + kp[_KP_RIGHT_SHOULDER, 1]) / 2
            lw_y = kp[_KP_LEFT_WRIST, 1]
            rw_y = kp[_KP_RIGHT_WRIST, 1]
            if lw_y < mean_sh_y and rw_y < mean_sh_y:
                return "catching", 0.60

        # ── blocking ─────────────────────────────────────────────────
        if (
            _kp_valid(_KP_LEFT_HIP)
            and _kp_valid(_KP_RIGHT_HIP)
            and _kp_valid(_KP_LEFT_ELBOW)
            and _kp_valid(_KP_RIGHT_ELBOW)
        ):
            mean_hip_y = (kp[_KP_LEFT_HIP, 1] + kp[_KP_RIGHT_HIP, 1]) / 2
            hip_ratio = (mean_hip_y - bbox[1]) / bbox_h
            elbow_spread = abs(kp[_KP_LEFT_ELBOW, 0] - kp[_KP_RIGHT_ELBOW, 0])
            bbox_w = bbox[2] - bbox[0]
            if hip_ratio > 0.55 and elbow_spread > bbox_w * 0.6:
                return "blocking", 0.60

        return None, 0.0

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _angle_between(v1: tuple[float, float], v2: tuple[float, float]) -> float:
        """Unsigned angle in degrees between two 2-D vectors."""
        m1 = math.hypot(*v1)
        m2 = math.hypot(*v2)
        if m1 < 1e-9 or m2 < 1e-9:
            return 0.0
        cos_a = (v1[0] * v2[0] + v1[1] * v2[1]) / (m1 * m2)
        cos_a = max(-1.0, min(1.0, cos_a))
        return math.degrees(math.acos(cos_a))

    @staticmethod
    def _iou(
        a: tuple[float, float, float, float],
        b: tuple[float, float, float, float],
    ) -> float:
        """Intersection-over-Union for two ``(x1, y1, x2, y2)`` boxes."""
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0
