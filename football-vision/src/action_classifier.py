"""Classify what each tracked player is doing.

Three-tier system:

**TIER 1** — auto-calibrating speed heuristics.  During the first
``calibration_frames`` (default 150) frames, collects all player speeds
and computes percentile-based thresholds automatically.

**TIER 2** — football-specific actions.  After snap detection, classifies
context-dependent actions like ``pass_rushing``, ``dropping_back``,
``running_route``, ``ball_carrier``, etc.

**TIER 3** — optional pose-based refinement (requires GPU and
``config.use_pose_estimation = True``).  Detects ``blocking``,
``throwing``, ``catching``, and ``fallen``.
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
_MIN_HISTORY = 3

_DEFAULT_CALIBRATION_FRAMES = 150


# ── Data classes ──────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class PlayerAction:
    """Result of classifying a single player's action.

    Attributes:
        primary_action:         Most-likely action label.
        confidence:             Classifier confidence in ``[0, 1]``.
        secondary_action:       Runner-up action.
        speed_mph:              Estimated speed in MPH, or ``None``.
        is_near_ball:           Player within ball-proximity threshold.
        distance_to_ball_yards: Distance to ball in yards, or ``None``.
        estimated_role:         Formation role (``lineman``, ``quarterback``,
                                ``wide_receiver``, ``defensive_back``, or
                                ``None`` if not determined).
        role_confidence:        Confidence in the role estimate.
    """

    primary_action: str
    confidence: float
    secondary_action: str | None = None
    speed_mph: float | None = None
    is_near_ball: bool = False
    distance_to_ball_yards: float | None = None
    estimated_role: str | None = None
    role_confidence: float = 0.0


# ── Speed calibrator ──────────────────────────────────────────────────

class _SpeedCalibrator:
    """Collect speed samples and compute percentile-based thresholds."""

    def __init__(self, warmup_frames: int = _DEFAULT_CALIBRATION_FRAMES) -> None:
        self._warmup = warmup_frames
        self._samples: list[float] = []
        self._frames_seen: int = 0
        self.is_calibrated: bool = False

        self.thresh_stationary: float = 0.0
        self.thresh_walking_max: float = 0.0
        self.thresh_jogging_max: float = 0.0
        self.thresh_sprinting_min: float = 0.0

    def feed(self, speeds: list[float]) -> None:
        """Add speed samples from one frame."""
        self._frames_seen += 1
        self._samples.extend(speeds)

        if self._frames_seen >= self._warmup and not self.is_calibrated:
            self._compute()

    def _compute(self) -> None:
        if len(self._samples) < 20:
            logger.warning("Auto-calibration: only %d speed samples — "
                           "keeping defaults.", len(self._samples))
            return

        s = sorted(self._samples)
        n = len(s)
        self.thresh_stationary = s[int(n * 0.10)]
        self.thresh_walking_max = s[int(n * 0.35)]
        self.thresh_jogging_max = s[int(n * 0.70)]
        self.thresh_sprinting_min = s[int(n * 0.85)]
        self.is_calibrated = True

        logger.info(
            "Auto-calibrated speed thresholds from %d samples over %d frames:\n"
            "  stationary   < %.2f px/frame\n"
            "  walking      < %.2f px/frame\n"
            "  jogging      < %.2f px/frame\n"
            "  sprinting    > %.2f px/frame",
            n, self._frames_seen,
            self.thresh_stationary,
            self.thresh_walking_max,
            self.thresh_jogging_max,
            self.thresh_sprinting_min,
        )


# ── Formation analyser ───────────────────────────────────────────────

class FormationAnalyzer:
    """Detect line of scrimmage and assign pre-snap formation roles.

    Roles are assigned as a best-effort heuristic based on pixel
    positions relative to the densest cluster of stationary players.
    """

    def __init__(self, pixels_per_yard: float | None = None) -> None:
        self._ppy = pixels_per_yard or 10.0
        self._los_x: float | None = None
        self._roles: dict[int, tuple[str, float]] = {}

    @property
    def line_of_scrimmage_x(self) -> float | None:
        return self._los_x

    @property
    def roles(self) -> dict[int, tuple[str, float]]:
        """``{track_id: (role, confidence)}``."""
        return dict(self._roles)

    def analyse(
        self,
        tracks: list[TrackedPlayer],
        team_labels: dict[int, int],
    ) -> dict[int, tuple[str, float]]:
        """Assign formation roles to stationary players.

        Args:
            tracks:      Active player tracks.
            team_labels: ``{track_id: team_id}``.

        Returns:
            ``{track_id: (role_name, confidence)}``.
        """
        self._roles.clear()
        players = [
            t for t in tracks
            if t.track_id != BALL_TRACK_ID and t.is_active
        ]
        if len(players) < 6:
            return self._roles

        stationary = [
            t for t in players if math.hypot(*t.velocity) < 1.5
        ]
        if len(stationary) < 4:
            return self._roles

        # Find line of scrimmage as the x-position with the densest cluster
        xs = [t.center[0] for t in stationary]
        self._los_x = self._find_los(xs)
        if self._los_x is None:
            return self._roles

        los = self._los_x
        ppy = self._ppy

        # Separate by side of LOS
        for t in players:
            speed = math.hypot(*t.velocity)
            if speed > 2.0:
                continue

            dx_px = t.center[0] - los
            dx_yd = abs(dx_px) / ppy
            team = team_labels.get(t.track_id)

            if dx_yd < 2.0:
                self._roles[t.track_id] = ("lineman", 0.70)
            elif dx_yd > 10.0:
                self._roles[t.track_id] = ("wide_receiver", 0.55)
            elif dx_yd > 7.0 and dx_px * self._offense_direction(team) < 0:
                self._roles[t.track_id] = ("defensive_back", 0.50)

        # Try to identify QB: single player slightly behind the offensive line
        off_team = self._guess_offense_team(stationary, team_labels)
        if off_team is not None:
            qb_candidates = [
                t for t in players
                if team_labels.get(t.track_id) == off_team
                and t.track_id not in self._roles
                and math.hypot(*t.velocity) < 1.5
            ]
            if len(qb_candidates) == 1:
                self._roles[qb_candidates[0].track_id] = ("quarterback", 0.60)
            elif len(qb_candidates) > 1:
                behind = sorted(
                    qb_candidates,
                    key=lambda t: abs(t.center[0] - los),
                )
                if len(behind) >= 1:
                    dx = abs(behind[0].center[0] - los) / ppy
                    if 2.0 < dx < 6.0:
                        self._roles[behind[0].track_id] = ("quarterback", 0.55)

        return self._roles

    @staticmethod
    def _find_los(xs: list[float]) -> float | None:
        """Find the x-coordinate with the most clustering of stationary players."""
        if not xs:
            return None
        xs_sorted = sorted(xs)
        best_count = 0
        best_x = xs_sorted[len(xs_sorted) // 2]
        window = 40.0
        for x in xs_sorted:
            count = sum(1 for ox in xs_sorted if abs(ox - x) < window)
            if count > best_count:
                best_count = count
                best_x = x
        return best_x

    @staticmethod
    def _guess_offense_team(
        stationary: list[TrackedPlayer],
        team_labels: dict[int, int],
    ) -> int | None:
        """Heuristic: the team with more linemen near the LOS is offense."""
        team_counts: dict[int, int] = {}
        for t in stationary:
            tid = team_labels.get(t.track_id)
            if tid is not None and tid >= 0:
                team_counts[tid] = team_counts.get(tid, 0) + 1
        if not team_counts:
            return None
        return max(team_counts, key=team_counts.get)  # type: ignore[arg-type]

    @staticmethod
    def _offense_direction(team: int | None) -> float:
        """Convention: team 0 faces right (+x), team 1 faces left (-x)."""
        if team == 0:
            return 1.0
        return -1.0


# ── Classifier ────────────────────────────────────────────────────────

class ActionClassifier:
    """Per-player action classification with auto-calibration and football context.

    Parameters:
        config: Pipeline configuration.
    """

    TIER1_ACTIONS: list[str] = [
        "stationary", "walking", "jogging", "sprinting",
        "backpedaling", "cutting", "converging_on_ball",
    ]

    FOOTBALL_ACTIONS: list[str] = [
        "pass_rushing", "dropping_back", "running_route",
        "run_blocking", "pursuing_ball_carrier", "ball_carrier",
    ]

    TIER2_ACTIONS: list[str] = [
        "blocking", "throwing", "catching", "fallen",
    ]

    def __init__(self, config: Config) -> None:
        self.config = config
        self._pose_model = None
        self._pose_available = False

        cal_frames = getattr(config, "calibration_frames", _DEFAULT_CALIBRATION_FRAMES)
        self._calibrator = _SpeedCalibrator(warmup_frames=cal_frames)
        self._formation = FormationAnalyzer(
            pixels_per_yard=getattr(config, "pixels_per_yard_hint", None),
        )

        # Snap / play state (exposed for PlayStateMachine)
        self._snap_detected: bool = False
        self._stationary_history: deque[float] = deque(maxlen=10)

        if config.use_pose_estimation and config.device != "cpu":
            self._load_pose_model()

        logger.info(
            "ActionClassifier initialised (window=%d, pose=%s, "
            "auto_calibrate=%d frames).",
            config.action_window_frames,
            "enabled" if self._pose_available else "disabled",
            cal_frames,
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
        team_labels: dict[int, int] | None = None,
        is_live_play: bool = False,
    ) -> dict[int, PlayerAction]:
        """Classify the current action for every active player track.

        Args:
            tracks:           Active tracked players.
            ball_track:       The ball track, or ``None``.
            frame:            Current BGR frame (for TIER 2 pose).
            pixels_per_yard:  Pixels-per-yard ratio from field mapping.
            team_labels:      ``{track_id: team_id}`` for formation analysis.
            is_live_play:     ``True`` when the play state machine says
                              the ball is live.

        Returns:
            ``{track_id: PlayerAction}`` for every active player.
        """
        player_tracks = [
            t for t in tracks if t.track_id != BALL_TRACK_ID and t.is_active
        ]

        # Feed calibrator
        frame_speeds: list[float] = []
        for tp in player_tracks:
            if len(tp.position_history) >= 2:
                frame_speeds.append(math.hypot(*tp.velocity))
        if frame_speeds:
            self._calibrator.feed(frame_speeds)

        # Update formation if pre-snap
        roles: dict[int, tuple[str, float]] = {}
        if not is_live_play and team_labels:
            self._formation._ppy = pixels_per_yard or 10.0
            roles = self._formation.analyse(player_tracks, team_labels)

        # Pose inference
        pose_map: dict[int, np.ndarray] = {}
        if self._pose_available and frame is not None:
            pose_map = self._run_pose(frame, player_tracks)

        # Classify each player
        results: dict[int, PlayerAction] = {}
        for tp in player_tracks:
            action = self._classify_single(
                tp, ball_track, pose_map.get(tp.track_id),
                pixels_per_yard, roles, team_labels or {},
                is_live_play, player_tracks,
            )
            results[tp.track_id] = action

        return results

    @property
    def is_calibrated(self) -> bool:
        return self._calibrator.is_calibrated

    @property
    def formation_roles(self) -> dict[int, tuple[str, float]]:
        return self._formation.roles

    @property
    def line_of_scrimmage_x(self) -> float | None:
        return self._formation.line_of_scrimmage_x

    # ------------------------------------------------------------------
    # Calibration helper (static, kept for backward compatibility)
    # ------------------------------------------------------------------

    @staticmethod
    def calibrate(
        speed_samples: list[float],
        fps: float = 30.0,
    ) -> dict[str, float]:
        """Print speed statistics and suggest threshold starting values."""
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
    # TIER 1 — speed heuristics (auto-calibrated when ready)
    # ------------------------------------------------------------------

    def _classify_single(
        self,
        track: TrackedPlayer,
        ball_track: TrackedPlayer | None,
        keypoints: np.ndarray | None,
        pixels_per_yard: float | None,
        roles: dict[int, tuple[str, float]],
        team_labels: dict[int, int],
        is_live_play: bool,
        all_tracks: list[TrackedPlayer],
    ) -> PlayerAction:
        """Full classification pipeline for one player."""
        positions = list(track.position_history)
        role_info = roles.get(track.track_id)
        est_role = role_info[0] if role_info else None
        role_conf = role_info[1] if role_info else 0.0

        if len(positions) < _MIN_HISTORY:
            return PlayerAction(
                primary_action="unknown", confidence=0.3,
                estimated_role=est_role, role_confidence=role_conf,
            )

        window = self.config.action_window_frames
        recent = positions[-window:]

        velocities = [
            (recent[i + 1][0] - recent[i][0], recent[i + 1][1] - recent[i][1])
            for i in range(len(recent) - 1)
        ]
        speeds = [math.hypot(vx, vy) for vx, vy in velocities]
        avg_speed = statistics.mean(speeds) if speeds else 0.0

        speed_action, speed_conf = self._label_by_speed(avg_speed)

        primary = speed_action
        confidence = speed_conf
        secondary: str | None = None

        # Backpedaling (checked before cutting — more specific)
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

        # Ball proximity
        is_near, dist_px = self._ball_proximity(track, ball_track)
        is_converging = self._ball_converging(track, ball_track)

        if is_converging and primary not in ("cutting", "backpedaling"):
            secondary = primary
            primary = "converging_on_ball"
            confidence = 0.75

        # Football-specific actions (only during live play)
        if is_live_play:
            fb_action, fb_conf = self._football_action(
                track, ball_track, avg_speed, team_labels,
                all_tracks, est_role,
            )
            if fb_action is not None and fb_conf > confidence * 0.9:
                secondary = primary
                primary = fb_action
                confidence = fb_conf

        # TIER 2 pose override
        if keypoints is not None:
            pose_action, pose_conf = self._tier2_from_keypoints(
                keypoints, track.bbox,
            )
            if pose_action is not None and pose_conf > confidence:
                secondary = primary
                primary = pose_action
                confidence = pose_conf

        # Unit conversions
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
            estimated_role=est_role,
            role_confidence=round(role_conf, 2),
        )

    def _label_by_speed(self, speed: float) -> tuple[str, float]:
        """Map average speed to a locomotion label.

        Uses auto-calibrated thresholds when available, otherwise falls
        back to ``Config`` defaults.
        """
        cal = self._calibrator
        if cal.is_calibrated:
            if speed < cal.thresh_stationary:
                return "stationary", 0.90
            if speed < cal.thresh_walking_max:
                return "walking", 0.85
            if speed < cal.thresh_jogging_max:
                return "jogging", 0.85
            return "sprinting", 0.85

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
        self, positions: list[tuple[float, float]],
    ) -> tuple[bool, float]:
        """Detect motion roughly opposite to the dominant travel direction."""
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
    # Football-specific actions (post-snap)
    # ------------------------------------------------------------------

    def _football_action(
        self,
        track: TrackedPlayer,
        ball_track: TrackedPlayer | None,
        avg_speed: float,
        team_labels: dict[int, int],
        all_tracks: list[TrackedPlayer],
        role: str | None,
    ) -> tuple[str | None, float]:
        """Attempt football-specific classification during live play."""
        los_x = self._formation.line_of_scrimmage_x
        if los_x is None:
            return None, 0.0

        speed = avg_speed
        tid = track.track_id
        team = team_labels.get(tid)

        # Ball carrier: closest to ball, moving forward, with ball
        if ball_track is not None and ball_track.is_active:
            dist_to_ball = math.hypot(
                track.center[0] - ball_track.center[0],
                track.center[1] - ball_track.center[1],
            )
            if dist_to_ball < 50.0 and speed > 3.0:
                others_closer = sum(
                    1 for t in all_tracks
                    if t.track_id != tid and t.track_id != BALL_TRACK_ID
                    and t.is_active
                    and math.hypot(
                        t.center[0] - ball_track.center[0],
                        t.center[1] - ball_track.center[1],
                    ) < dist_to_ball
                )
                if others_closer == 0:
                    return "ball_carrier", 0.70

            # Pursuing ball carrier
            carrier = self._find_ball_carrier(ball_track, all_tracks)
            if carrier is not None and carrier.track_id != tid:
                carrier_team = team_labels.get(carrier.track_id)
                if carrier_team is not None and carrier_team != team:
                    dist_to_carrier = math.hypot(
                        track.center[0] - carrier.center[0],
                        track.center[1] - carrier.center[1],
                    )
                    if dist_to_carrier < 200.0 and speed > 5.0:
                        closing = self._is_closing(track, carrier)
                        if closing:
                            return "pursuing_ball_carrier", 0.65

        # QB dropping back
        if role == "quarterback" and speed > 2.0:
            positions = list(track.position_history)
            if len(positions) >= 5:
                dx = positions[-1][0] - positions[-5][0]
                # QB moves away from LOS
                if abs(dx) > 10.0:
                    return "dropping_back", 0.65

        # Pass rushing — defensive player moving fast toward QB area
        if role not in ("quarterback", "wide_receiver") and speed > 6.0:
            qb_tracks = [
                t for t in all_tracks
                if t.track_id != tid
                and self._formation.roles.get(t.track_id, (None,))[0] == "quarterback"
            ]
            if qb_tracks:
                qb = qb_tracks[0]
                dist = math.hypot(
                    track.center[0] - qb.center[0],
                    track.center[1] - qb.center[1],
                )
                if dist < 200.0 and self._is_closing(track, qb):
                    return "pass_rushing", 0.60

        # Running route — WR moving fast away from LOS with direction changes
        if role == "wide_receiver" and speed > 5.0:
            return "running_route", 0.55

        # Run blocking — lineman moving laterally or forward as group
        if role == "lineman" and 2.0 < speed < 8.0:
            return "run_blocking", 0.50

        return None, 0.0

    def _find_ball_carrier(
        self,
        ball_track: TrackedPlayer,
        all_tracks: list[TrackedPlayer],
    ) -> TrackedPlayer | None:
        """Find the active player closest to the ball."""
        best: TrackedPlayer | None = None
        best_dist = float("inf")
        for t in all_tracks:
            if t.track_id == BALL_TRACK_ID or not t.is_active:
                continue
            d = math.hypot(
                t.center[0] - ball_track.center[0],
                t.center[1] - ball_track.center[1],
            )
            if d < best_dist:
                best_dist = d
                best = t
        return best if best_dist < 80.0 else None

    @staticmethod
    def _is_closing(a: TrackedPlayer, b: TrackedPlayer) -> bool:
        """True if the distance from a to b is shrinking."""
        ah = list(a.position_history)
        bh = list(b.position_history)
        if len(ah) < 4 or len(bh) < 4:
            return False
        d_now = math.hypot(ah[-1][0] - bh[-1][0], ah[-1][1] - bh[-1][1])
        d_old = math.hypot(ah[-4][0] - bh[-4][0], ah[-4][1] - bh[-4][1])
        return d_now < d_old * 0.85

    # ------------------------------------------------------------------
    # Ball proximity
    # ------------------------------------------------------------------

    def _ball_proximity(
        self,
        track: TrackedPlayer,
        ball_track: TrackedPlayer | None,
    ) -> tuple[bool, float | None]:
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
        if ball_track is None or not ball_track.is_active:
            return False
        t_hist = list(track.position_history)
        b_hist = list(ball_track.position_history)
        if len(t_hist) < 6 or len(b_hist) < 6:
            return False
        dist_now = math.hypot(
            t_hist[-1][0] - b_hist[-1][0], t_hist[-1][1] - b_hist[-1][1],
        )
        dist_old = math.hypot(
            t_hist[-6][0] - b_hist[-6][0], t_hist[-6][1] - b_hist[-6][1],
        )
        if dist_old < 1.0:
            return False
        return (dist_old - dist_now) / dist_old > 0.30

    # ------------------------------------------------------------------
    # TIER 2 — pose-based classification
    # ------------------------------------------------------------------

    def _load_pose_model(self) -> None:
        try:
            from ultralytics import YOLO
            self._pose_model = YOLO(self.config.pose_model_path)
            self._pose_model.to(self.config.device)
            self._pose_available = True
            logger.info("Pose model '%s' loaded.", self.config.pose_model_path)
        except Exception:
            logger.warning(
                "Could not load pose model '%s' — TIER 2 disabled.",
                self.config.pose_model_path, exc_info=True,
            )
            self._pose_available = False

    def _run_pose(
        self, frame: np.ndarray, tracks: list[TrackedPlayer],
    ) -> dict[int, np.ndarray]:
        results = self._pose_model.predict(
            source=frame, conf=self.config.confidence_threshold, verbose=False,
        )
        if not results or results[0].keypoints is None:
            return {}

        kps_xy = results[0].keypoints.xy.cpu().numpy()
        kps_cf = results[0].keypoints.conf.cpu().numpy()
        det_xyxy = results[0].boxes.xyxy.cpu().numpy()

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
                    [kps_xy[best_idx], kps_cf[best_idx, :, None]], axis=1,
                )
                pose_map[tp.track_id] = kp
        return pose_map

    def _tier2_from_keypoints(
        self, kp: np.ndarray, bbox: tuple[float, float, float, float],
    ) -> tuple[str | None, float]:
        bbox_h = bbox[3] - bbox[1]
        if bbox_h < 10:
            return None, 0.0

        def _kp_valid(idx: int) -> bool:
            return float(kp[idx, 2]) >= _KP_CONF_THRESHOLD

        # fallen / down
        if (
            _kp_valid(_KP_LEFT_SHOULDER) and _kp_valid(_KP_RIGHT_SHOULDER)
            and _kp_valid(_KP_LEFT_HIP) and _kp_valid(_KP_RIGHT_HIP)
        ):
            mean_sh_y = (kp[_KP_LEFT_SHOULDER, 1] + kp[_KP_RIGHT_SHOULDER, 1]) / 2
            mean_hip_y = (kp[_KP_LEFT_HIP, 1] + kp[_KP_RIGHT_HIP, 1]) / 2
            if abs(mean_sh_y - mean_hip_y) / bbox_h < 0.12:
                return "fallen", 0.80

        # throwing
        if _kp_valid(_KP_LEFT_SHOULDER) and _kp_valid(_KP_RIGHT_SHOULDER):
            mean_sh_y = (kp[_KP_LEFT_SHOULDER, 1] + kp[_KP_RIGHT_SHOULDER, 1]) / 2
            for wrist_idx in (_KP_LEFT_WRIST, _KP_RIGHT_WRIST):
                if _kp_valid(wrist_idx) and kp[wrist_idx, 1] < mean_sh_y - bbox_h * 0.15:
                    return "throwing", 0.65

        # catching
        if (
            _kp_valid(_KP_LEFT_WRIST) and _kp_valid(_KP_RIGHT_WRIST)
            and _kp_valid(_KP_LEFT_SHOULDER) and _kp_valid(_KP_RIGHT_SHOULDER)
        ):
            mean_sh_y = (kp[_KP_LEFT_SHOULDER, 1] + kp[_KP_RIGHT_SHOULDER, 1]) / 2
            if kp[_KP_LEFT_WRIST, 1] < mean_sh_y and kp[_KP_RIGHT_WRIST, 1] < mean_sh_y:
                return "catching", 0.60

        # blocking
        if (
            _kp_valid(_KP_LEFT_HIP) and _kp_valid(_KP_RIGHT_HIP)
            and _kp_valid(_KP_LEFT_ELBOW) and _kp_valid(_KP_RIGHT_ELBOW)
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
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0
