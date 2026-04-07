"""Jersey-colour clustering to assign players to teams.

Extracts colour descriptors from three body zones (helmet, jersey,
pants), masks out skin, grass, and shadows, detects referee stripe
patterns, and clusters players into teams using K-Means on the
concatenated 9-dim colour vector.

Team assignments are stabilised with a lock mechanism: once a track
has the same team for ``team_lock_frames`` consecutive frames, the
assignment is locked and can only be overridden by
``team_override_frames`` consecutive disagreements.

Special team IDs:
* ``-1`` — referee
* ``-2`` — staff / coach (unusual colours, no team match)
"""

from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING

import cv2
import numpy as np
from sklearn.cluster import KMeans

from src.tracking import BALL_TRACK_ID, TrackedPlayer

if TYPE_CHECKING:
    from config import Config

logger = logging.getLogger(__name__)

# ── HSV mask ranges (OpenCV: H 0-180, S 0-255, V 0-255) ─────────────

_SKIN_LOWER_1 = np.array([0, 40, 50], dtype=np.uint8)
_SKIN_UPPER_1 = np.array([25, 180, 255], dtype=np.uint8)
_SKIN_LOWER_2 = np.array([160, 40, 50], dtype=np.uint8)
_SKIN_UPPER_2 = np.array([180, 180, 255], dtype=np.uint8)

_GRASS_LOWER = np.array([35, 40, 30], dtype=np.uint8)
_GRASS_UPPER = np.array([85, 255, 255], dtype=np.uint8)

_SHADOW_V_MAX = 35

# ── Tuneable constants ────────────────────────────────────────────────

COLOR_HISTORY_MAXLEN: int = 10
MIN_VALID_PIXELS: int = 30
MIN_BBOX_DIM: int = 10
REFEREE_THRESHOLD_FACTOR: float = 2.5
STAFF_THRESHOLD_FACTOR: float = 3.5
MIN_TRACKS_TO_FIT: int = 4

TEAM_LOCK_FRAMES_DEFAULT: int = 15
TEAM_OVERRIDE_FRAMES_DEFAULT: int = 10

_STRIPE_BRIGHTNESS_STD_THRESHOLD: float = 45.0
_WHITE_V_MIN: int = 200
_WHITE_S_MAX: int = 40

_FEATURE_DIM: int = 9  # 3 zones × 3 channels


class TeamClassifier:
    """Cluster tracked players into teams by multi-zone jersey colour.

    Parameters:
        config: Pipeline configuration — ``num_teams`` is read from here.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._team_kmeans: KMeans | None = None
        self._team_centroids: np.ndarray | None = None
        self._referee_threshold: float = float("inf")
        self._staff_threshold: float = float("inf")
        self._is_fitted: bool = False
        self._color_history: dict[int, deque[np.ndarray]] = {}
        self._team_assignments: dict[int, int] = {}

        # Stable assignment locking
        self._lock_frames = getattr(config, "team_lock_frames", TEAM_LOCK_FRAMES_DEFAULT)
        self._override_frames = getattr(config, "team_override_frames", TEAM_OVERRIDE_FRAMES_DEFAULT)
        self._assignment_streak: dict[int, int] = {}
        self._locked_teams: dict[int, int] = {}
        self._disagree_streak: dict[int, int] = {}

        # White-jersey state
        self._white_team: int | None = None

        logger.info("TeamClassifier initialised (num_teams=%d).", config.num_teams)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify_teams(
        self,
        tracks: list[TrackedPlayer],
        frame: np.ndarray,
    ) -> dict[int, int]:
        """Classify every active player track into a team, referee, or staff.

        Returns:
            ``{track_id: team_id}`` where ``team_id`` is ``0..N-1``,
            ``-1`` for referees, or ``-2`` for staff/coaches.
        """
        player_tracks = [
            t for t in tracks if t.track_id != BALL_TRACK_ID and t.is_active
        ]

        self._update_color_buffers(player_tracks, frame)

        robust_colors = self._collect_robust_colors(player_tracks)

        if not self._is_fitted:
            all_robust = self._collect_all_robust_colors()
            n_needed = max(self.config.num_teams, MIN_TRACKS_TO_FIT)
            if len(all_robust) >= n_needed:
                self._fit_teams(np.array(list(all_robust.values())))
            else:
                logger.debug(
                    "Waiting for more tracks to fit (%d / %d).",
                    len(all_robust), n_needed,
                )

        return self._assign_teams(player_tracks, robust_colors, frame)

    def get_team_colors(self) -> dict[int, tuple[int, int, int]]:
        """Return a BGR colour for each team, suitable for annotation.

        Uses the jersey zone (middle 3 channels) of each centroid.
        """
        if self._team_centroids is None:
            return {}

        colors: dict[int, tuple[int, int, int]] = {}
        for team_id in range(len(self._team_centroids)):
            jersey_hsv = self._team_centroids[team_id][3:6]
            hsv_px = np.array(
                [[[int(jersey_hsv[0]), int(jersey_hsv[1]), int(jersey_hsv[2])]]],
                dtype=np.uint8,
            )
            bgr_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)
            b, g, r = bgr_px[0, 0]
            colors[team_id] = (int(b), int(g), int(r))
        return colors

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def reset(self) -> None:
        """Clear all learned state."""
        self._team_kmeans = None
        self._team_centroids = None
        self._referee_threshold = float("inf")
        self._staff_threshold = float("inf")
        self._is_fitted = False
        self._color_history.clear()
        self._team_assignments.clear()
        self._locked_teams.clear()
        self._assignment_streak.clear()
        self._disagree_streak.clear()
        self._white_team = None
        logger.info("TeamClassifier state reset.")

    # ------------------------------------------------------------------
    # Colour extraction — 3 zones with masking
    # ------------------------------------------------------------------

    def extract_jersey_color(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        """Extract a 9-dim colour descriptor [helmet_HSV, jersey_HSV, pants_HSV].

        Masks out skin, grass, and shadow pixels from each zone before
        computing the dominant colour.

        Args:
            frame: Full BGR frame.
            bbox:  ``(x1, y1, x2, y2)`` bounding box.

        Returns:
            ``(9,)`` float32 array, or ``None`` if the crop is too small
            or all pixels are masked.
        """
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w_frame, int(bbox[2]))
        y2 = min(h_frame, int(bbox[3]))

        if (x2 - x1) < MIN_BBOX_DIM or (y2 - y1) < MIN_BBOX_DIM:
            return None

        crop = frame[y1:y2, x1:x2]
        ch = crop.shape[0]

        # Split into 3 zones: top 20% helmet, middle 40% jersey, bottom 40% pants
        z_helmet = crop[:int(ch * 0.20), :]
        z_jersey = crop[int(ch * 0.20):int(ch * 0.60), :]
        z_pants = crop[int(ch * 0.60):, :]

        c_helmet = self._zone_dominant_color(z_helmet)
        c_jersey = self._zone_dominant_color(z_jersey)
        c_pants = self._zone_dominant_color(z_pants)

        if c_jersey is None:
            return None

        # Fall back for helmet/pants if too small
        if c_helmet is None:
            c_helmet = c_jersey
        if c_pants is None:
            c_pants = c_jersey

        return np.concatenate([c_helmet, c_jersey, c_pants]).astype(np.float32)

    def _zone_dominant_color(self, zone: np.ndarray) -> np.ndarray | None:
        """Extract the dominant non-skin, non-grass colour from a zone."""
        if zone.size == 0 or zone.shape[0] < 3 or zone.shape[1] < 3:
            return None

        hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
        mask = self._build_exclusion_mask(hsv)
        valid = hsv[mask == 0]

        if len(valid) < MIN_VALID_PIXELS:
            return None

        return self._dominant_color_k3(valid.astype(np.float32))

    @staticmethod
    def _build_exclusion_mask(hsv: np.ndarray) -> np.ndarray:
        """Build a binary mask of pixels to exclude (skin, grass, shadows)."""
        skin1 = cv2.inRange(hsv, _SKIN_LOWER_1, _SKIN_UPPER_1)
        skin2 = cv2.inRange(hsv, _SKIN_LOWER_2, _SKIN_UPPER_2)
        grass = cv2.inRange(hsv, _GRASS_LOWER, _GRASS_UPPER)
        shadows = (hsv[:, :, 2] < _SHADOW_V_MAX).astype(np.uint8) * 255
        return skin1 | skin2 | grass | shadows

    @staticmethod
    def _dominant_color_k3(pixels: np.ndarray) -> np.ndarray:
        """Dominant colour via KMeans(k=3): return the largest non-skin cluster."""
        k = min(3, len(pixels))
        if k < 1:
            return pixels.mean(axis=0)
        km = KMeans(n_clusters=k, n_init=1, max_iter=20, random_state=0)
        km.fit(pixels)
        _, counts = np.unique(km.labels_, return_counts=True)
        return km.cluster_centers_[int(np.argmax(counts))]

    # ------------------------------------------------------------------
    # Referee stripe detection
    # ------------------------------------------------------------------

    @staticmethod
    def detect_ref_stripes(
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> bool:
        """Check if the jersey zone has referee-like black-and-white stripes.

        Examines the standard deviation of brightness (V channel) across
        the jersey zone.  High std indicates alternating light/dark bands.
        """
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w_frame, int(bbox[2]))
        y2 = min(h_frame, int(bbox[3]))

        if (x2 - x1) < MIN_BBOX_DIM or (y2 - y1) < MIN_BBOX_DIM:
            return False

        crop = frame[y1:y2, x1:x2]
        ch = crop.shape[0]
        jersey = crop[int(ch * 0.20):int(ch * 0.60), :]
        if jersey.size == 0:
            return False

        gray = cv2.cvtColor(jersey, cv2.COLOR_BGR2GRAY)
        # Average brightness per column to find vertical bands
        col_means = gray.mean(axis=0)
        if len(col_means) < 5:
            return False

        return float(np.std(col_means)) > _STRIPE_BRIGHTNESS_STD_THRESHOLD

    # ------------------------------------------------------------------
    # White jersey handling
    # ------------------------------------------------------------------

    def _detect_white_team(self) -> None:
        """After fitting, check if either centroid's jersey zone is near-white."""
        if self._team_centroids is None:
            return
        self._white_team = None
        for tid in range(len(self._team_centroids)):
            jersey_hsv = self._team_centroids[tid][3:6]
            if jersey_hsv[2] > _WHITE_V_MIN and jersey_hsv[1] < _WHITE_S_MAX:
                self._white_team = tid
                logger.info("Team %d detected as white-jersey — "
                            "upweighting helmet/pants.", tid)
                break

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_robust_color(self, track_id: int) -> np.ndarray | None:
        buf = self._color_history.get(track_id)
        if not buf:
            return None
        return np.median(np.array(list(buf)), axis=0)

    def _update_color_buffers(
        self, player_tracks: list[TrackedPlayer], frame: np.ndarray,
    ) -> None:
        for tp in player_tracks:
            color = self.extract_jersey_color(frame, tp.bbox)
            if color is not None:
                buf = self._color_history.setdefault(
                    tp.track_id, deque(maxlen=COLOR_HISTORY_MAXLEN),
                )
                buf.append(color)

    def _collect_robust_colors(
        self, player_tracks: list[TrackedPlayer],
    ) -> dict[int, np.ndarray]:
        robust: dict[int, np.ndarray] = {}
        for tp in player_tracks:
            rc = self._get_robust_color(tp.track_id)
            if rc is not None:
                robust[tp.track_id] = rc
        return robust

    def _collect_all_robust_colors(self) -> dict[int, np.ndarray]:
        robust: dict[int, np.ndarray] = {}
        for tid in self._color_history:
            rc = self._get_robust_color(tid)
            if rc is not None:
                robust[tid] = rc
        return robust

    def _fit_teams(self, features: np.ndarray) -> None:
        """Fit KMeans on ``(N, 9)`` feature array.

        If a white-jersey team is detected, the feature weights are
        adjusted to rely more on helmet and pants.
        """
        k = self.config.num_teams
        self._team_kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
        self._team_kmeans.fit(features)
        self._team_centroids = self._team_kmeans.cluster_centers_.copy()

        residuals = np.linalg.norm(
            features - self._team_centroids[self._team_kmeans.labels_],
            axis=1,
        )
        mean_dist = float(np.mean(residuals)) if len(residuals) > 0 else 0.0
        self._referee_threshold = REFEREE_THRESHOLD_FACTOR * max(mean_dist, 1.0)
        self._staff_threshold = STAFF_THRESHOLD_FACTOR * max(mean_dist, 1.0)
        self._is_fitted = True

        self._detect_white_team()

        logger.info(
            "Team colours fitted (k=%d, 9-dim). Ref threshold: %.1f, "
            "Staff threshold: %.1f, White team: %s",
            k, self._referee_threshold, self._staff_threshold,
            self._white_team,
        )

    def _distance_to_centroids(self, color: np.ndarray) -> np.ndarray:
        """Weighted Euclidean distance to each centroid.

        When a white-jersey team exists, helmet (0:3) and pants (6:9)
        channels are upweighted for more discriminating power.
        """
        weights = np.ones(_FEATURE_DIM, dtype=np.float32)
        if self._white_team is not None:
            weights[0:3] = 1.5   # helmet
            weights[3:6] = 0.5   # jersey (less useful for white)
            weights[6:9] = 1.5   # pants

        diff = self._team_centroids - color
        return np.sqrt(((diff * weights) ** 2).sum(axis=1))

    def _predict_single(
        self, color: np.ndarray, frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> int:
        """Assign one colour vector to a team, referee (``-1``), or staff (``-2``)."""
        # Check for referee stripes first
        if self.detect_ref_stripes(frame, bbox):
            return -1

        dists = self._distance_to_centroids(color)
        nearest = int(np.argmin(dists))
        min_dist = dists[nearest]

        if min_dist > self._staff_threshold:
            return -2
        if min_dist > self._referee_threshold:
            return -1
        return nearest

    def _assign_teams(
        self,
        player_tracks: list[TrackedPlayer],
        robust_colors: dict[int, np.ndarray],
        frame: np.ndarray,
    ) -> dict[int, int]:
        """Build the final ``track_id → team_id`` mapping with locking."""
        result: dict[int, int] = {}
        for tp in player_tracks:
            tid = tp.track_id
            if tid in robust_colors and self._is_fitted:
                raw_team = self._predict_single(
                    robust_colors[tid], frame, tp.bbox,
                )
                team_id = self._apply_lock(tid, raw_team)
                result[tid] = team_id
                self._team_assignments[tid] = team_id
            elif tid in self._team_assignments:
                result[tid] = self._team_assignments[tid]
            else:
                result[tid] = -1
        return result

    # ------------------------------------------------------------------
    # Stable assignment locking
    # ------------------------------------------------------------------

    def _apply_lock(self, track_id: int, raw_team: int) -> int:
        """Apply the lock mechanism to stabilise team assignments.

        A track is locked after ``_lock_frames`` consecutive frames with
        the same team.  Once locked, it takes ``_override_frames``
        consecutive disagreements to change.
        """
        prev = self._team_assignments.get(track_id)

        if track_id in self._locked_teams:
            locked = self._locked_teams[track_id]
            if raw_team == locked:
                self._disagree_streak[track_id] = 0
                return locked
            else:
                streak = self._disagree_streak.get(track_id, 0) + 1
                self._disagree_streak[track_id] = streak
                if streak >= self._override_frames:
                    logger.debug("Track %d team override: %d → %d after %d frames.",
                                 track_id, locked, raw_team, streak)
                    self._locked_teams[track_id] = raw_team
                    self._disagree_streak[track_id] = 0
                    self._assignment_streak[track_id] = 1
                    return raw_team
                return locked

        # Not yet locked — count streak
        if raw_team == prev:
            streak = self._assignment_streak.get(track_id, 0) + 1
        else:
            streak = 1
        self._assignment_streak[track_id] = streak

        if streak >= self._lock_frames:
            self._locked_teams[track_id] = raw_team
            logger.debug("Track %d locked to team %d.", track_id, raw_team)

        return raw_team
