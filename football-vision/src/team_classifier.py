"""Jersey-colour clustering to assign players to teams.

Crops each tracked player, extracts a dominant-colour descriptor from
the jersey region, masks out skin tones and grass, and uses K-Means
(k = ``config.num_teams``) to split players into team clusters.
Referees are detected as colour outliers and receive ``team_id = -1``.

**Known limitations**

* Warmup jackets, rain gear, or undershirts that differ from the primary
  game jersey will confuse the classifier until the rolling colour buffer
  flushes stale samples (~10 frames).
* Very dark or very bright jerseys (near black/white) carry little hue
  information, which reduces separation quality.
* Hue in HSV wraps at 180° (OpenCV convention).  Two reds on opposite
  sides of the wrap-around will appear far apart in Euclidean space.
  This rarely matters in practice because football jerseys seldom
  straddle the boundary.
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

# ── Tuneable constants ────────────────────────────────────────────────

COLOR_HISTORY_MAXLEN: int = 10
MIN_VALID_PIXELS: int = 50
MIN_BBOX_DIM: int = 10
REFEREE_THRESHOLD_FACTOR: float = 2.5
MIN_TRACKS_TO_FIT: int = 4


class TeamClassifier:
    """Cluster tracked players into teams by jersey colour.

    Parameters:
        config: Pipeline configuration — ``num_teams`` is read from here.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._team_kmeans: KMeans | None = None
        self._team_centroids_hsv: np.ndarray | None = None
        self._referee_threshold: float = float("inf")
        self._is_fitted: bool = False
        self._color_history: dict[int, deque[np.ndarray]] = {}
        self._team_assignments: dict[int, int] = {}

        logger.info("TeamClassifier initialised (num_teams=%d).", config.num_teams)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify_teams(
        self,
        tracks: list[TrackedPlayer],
        frame: np.ndarray,
    ) -> dict[int, int]:
        """Classify every active player track into a team (or referee).

        On the first call with enough visible players the internal
        KMeans model is fitted.  Subsequent calls assign each player to
        the nearest team centroid.

        Args:
            tracks: Active tracked players for the current frame.
            frame:  Current BGR frame.

        Returns:
            ``{track_id: team_id}`` where ``team_id`` is in
            ``[0, num_teams)`` or ``-1`` for referees / outliers.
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
                    len(all_robust),
                    n_needed,
                )

        return self._assign_teams(player_tracks, robust_colors)

    def get_team_colors(self) -> dict[int, tuple[int, int, int]]:
        """Return a BGR colour for each team, suitable for annotation.

        Returns:
            ``{team_id: (B, G, R)}``.  Empty dict if the model has not
            been fitted yet.
        """
        if self._team_centroids_hsv is None:
            return {}

        colors: dict[int, tuple[int, int, int]] = {}
        for team_id, hsv in enumerate(self._team_centroids_hsv):
            hsv_pixel = np.array(
                [[[int(hsv[0]), int(hsv[1]), int(hsv[2])]]],
                dtype=np.uint8,
            )
            bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)
            b, g, r = bgr_pixel[0, 0]
            colors[team_id] = (int(b), int(g), int(r))
        return colors

    @property
    def is_fitted(self) -> bool:
        """Whether the team model has been fitted at least once."""
        return self._is_fitted

    def reset(self) -> None:
        """Clear all learned state (e.g. after a camera cut)."""
        self._team_kmeans = None
        self._team_centroids_hsv = None
        self._referee_threshold = float("inf")
        self._is_fitted = False
        self._color_history.clear()
        self._team_assignments.clear()
        logger.info("TeamClassifier state reset.")

    # ------------------------------------------------------------------
    # Colour extraction
    # ------------------------------------------------------------------

    def extract_jersey_color(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        """Extract the dominant jersey colour from a player crop.

        1. Crop bounding box (clipped to frame bounds).
        2. Take the upper 50 % (torso / jersey region).
        3. Convert to HSV.
        4. Mask out skin tones and grass/field green.
        5. Run KMeans(k=2) on remaining pixels; return the larger
           cluster's centroid.

        Args:
            frame: Full BGR frame.
            bbox:  ``(x1, y1, x2, y2)`` bounding box.

        Returns:
            A 3-element float array ``[H, S, V]``, or ``None`` if the
            crop is too small or all pixels were masked out.
        """
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w_frame, int(bbox[2]))
        y2 = min(h_frame, int(bbox[3]))

        if (x2 - x1) < MIN_BBOX_DIM or (y2 - y1) < MIN_BBOX_DIM:
            return None

        crop = frame[y1:y2, x1:x2]
        jersey = crop[: crop.shape[0] // 2, :]
        if jersey.size == 0:
            return None

        hsv = cv2.cvtColor(jersey, cv2.COLOR_BGR2HSV)

        skin1 = cv2.inRange(hsv, _SKIN_LOWER_1, _SKIN_UPPER_1)
        skin2 = cv2.inRange(hsv, _SKIN_LOWER_2, _SKIN_UPPER_2)
        grass = cv2.inRange(hsv, _GRASS_LOWER, _GRASS_UPPER)
        exclude = skin1 | skin2 | grass

        valid_pixels = hsv[exclude == 0]
        if len(valid_pixels) < MIN_VALID_PIXELS:
            return None

        return self._dominant_color(valid_pixels.astype(np.float32))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dominant_color(pixels: np.ndarray) -> np.ndarray:
        """Dominant colour via KMeans(k=2): return the larger cluster centroid.

        Args:
            pixels: ``(N, 3)`` float32 HSV array.

        Returns:
            ``(3,)`` HSV centroid of the largest cluster.
        """
        k = min(2, len(pixels))
        km = KMeans(n_clusters=k, n_init=1, max_iter=20, random_state=0)
        km.fit(pixels)
        _, counts = np.unique(km.labels_, return_counts=True)
        return km.cluster_centers_[int(np.argmax(counts))]

    def _get_robust_color(self, track_id: int) -> np.ndarray | None:
        """Median of the rolling colour buffer for *track_id*."""
        buf = self._color_history.get(track_id)
        if not buf:
            return None
        return np.median(np.array(list(buf)), axis=0)

    def _update_color_buffers(
        self,
        player_tracks: list[TrackedPlayer],
        frame: np.ndarray,
    ) -> None:
        """Extract and buffer the dominant jersey colour for every player."""
        for tp in player_tracks:
            color = self.extract_jersey_color(frame, tp.bbox)
            if color is not None:
                buf = self._color_history.setdefault(
                    tp.track_id, deque(maxlen=COLOR_HISTORY_MAXLEN)
                )
                buf.append(color)

    def _collect_robust_colors(
        self, player_tracks: list[TrackedPlayer]
    ) -> dict[int, np.ndarray]:
        """Return ``{track_id: robust_color}`` for current-frame players."""
        robust: dict[int, np.ndarray] = {}
        for tp in player_tracks:
            rc = self._get_robust_color(tp.track_id)
            if rc is not None:
                robust[tp.track_id] = rc
        return robust

    def _collect_all_robust_colors(self) -> dict[int, np.ndarray]:
        """Return ``{track_id: robust_color}`` for *every* buffered track.

        Used when deciding whether enough data exists to fit the team
        model — colours accumulate across frames even when not all
        players are visible simultaneously.
        """
        robust: dict[int, np.ndarray] = {}
        for tid in self._color_history:
            rc = self._get_robust_color(tid)
            if rc is not None:
                robust[tid] = rc
        return robust

    def _fit_teams(self, features: np.ndarray) -> None:
        """Fit KMeans on an ``(N, 3)`` array of HSV features.

        Also computes the referee-detection threshold from intra-cluster
        distances (mean distance to assigned centroid × a safety factor).
        """
        k = self.config.num_teams
        self._team_kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
        self._team_kmeans.fit(features)
        self._team_centroids_hsv = self._team_kmeans.cluster_centers_.copy()

        residuals = np.linalg.norm(
            features - self._team_centroids_hsv[self._team_kmeans.labels_],
            axis=1,
        )
        mean_dist = float(np.mean(residuals)) if len(residuals) > 0 else 0.0
        self._referee_threshold = REFEREE_THRESHOLD_FACTOR * max(mean_dist, 1.0)
        self._is_fitted = True

        logger.info(
            "Team colours fitted (k=%d).  Centroids HSV: %s  "
            "Referee threshold: %.1f",
            k,
            self._team_centroids_hsv.round(1).tolist(),
            self._referee_threshold,
        )

    def _predict_single(self, color: np.ndarray) -> int:
        """Assign one HSV colour to a team, or ``-1`` for referee / outlier."""
        dists = np.linalg.norm(self._team_centroids_hsv - color, axis=1)
        nearest = int(np.argmin(dists))
        if dists[nearest] > self._referee_threshold:
            return -1
        return nearest

    def _assign_teams(
        self,
        player_tracks: list[TrackedPlayer],
        robust_colors: dict[int, np.ndarray],
    ) -> dict[int, int]:
        """Build the final ``track_id → team_id`` mapping."""
        result: dict[int, int] = {}
        for tp in player_tracks:
            tid = tp.track_id
            if tid in robust_colors and self._is_fitted:
                team_id = self._predict_single(robust_colors[tid])
                result[tid] = team_id
                self._team_assignments[tid] = team_id
            elif tid in self._team_assignments:
                result[tid] = self._team_assignments[tid]
            else:
                result[tid] = -1
        return result
