"""Unit tests for the team classifier module."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
import pytest

from config import Config
from src.team_classifier import (
    COLOR_HISTORY_MAXLEN,
    MIN_BBOX_DIM,
    MIN_VALID_PIXELS,
    TeamClassifier,
)
from src.tracking import BALL_TRACK_ID, TrackedPlayer


# ── Helpers ──────────────────────────────────────────────────────────

def _make_track(
    track_id: int,
    bbox: tuple[float, float, float, float] = (100, 100, 200, 300),
) -> TrackedPlayer:
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    return TrackedPlayer(
        track_id=track_id, bbox=bbox, confidence=0.9, center=(cx, cy)
    )


def _solid_color_frame(
    bgr: tuple[int, int, int],
    height: int = 480,
    width: int = 640,
) -> np.ndarray:
    """Create a frame filled with a single BGR colour."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = bgr
    return frame


def _two_team_frame(
    bgr_left: tuple[int, int, int],
    bgr_right: tuple[int, int, int],
    height: int = 480,
    width: int = 640,
) -> np.ndarray:
    """Left half one colour, right half another."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    mid = width // 2
    frame[:, :mid] = bgr_left
    frame[:, mid:] = bgr_right
    return frame


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def config() -> Config:
    return Config(device="cpu", num_teams=2)


@pytest.fixture
def classifier(config: Config) -> TeamClassifier:
    return TeamClassifier(config)


# ── Initialisation ───────────────────────────────────────────────────

class TestInit:
    def test_not_fitted(self, classifier: TeamClassifier) -> None:
        assert classifier.is_fitted is False

    def test_team_colors_empty_before_fit(self, classifier: TeamClassifier) -> None:
        assert classifier.get_team_colors() == {}


# ── Colour extraction ────────────────────────────────────────────────

class TestColorExtraction:
    def test_solid_blue_jersey(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0))  # BGR blue
        color = classifier.extract_jersey_color(frame, (50, 50, 200, 300))
        assert color is not None
        assert color.shape == (3,)

    def test_solid_red_jersey(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((0, 0, 255))  # BGR red
        color = classifier.extract_jersey_color(frame, (50, 50, 200, 300))
        assert color is not None

    def test_grass_green_masked_out(self, classifier: TeamClassifier) -> None:
        """A pure-grass-green frame should yield None (all pixels masked)."""
        frame = _solid_color_frame((0, 128, 0))  # BGR green
        color = classifier.extract_jersey_color(frame, (50, 50, 200, 300))
        assert color is None

    def test_too_small_bbox_returns_none(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0))
        tiny_bbox = (100, 100, 100 + MIN_BBOX_DIM - 1, 100 + MIN_BBOX_DIM - 1)
        assert classifier.extract_jersey_color(frame, tiny_bbox) is None

    def test_bbox_clipped_to_frame(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0), height=200, width=200)
        color = classifier.extract_jersey_color(frame, (-50, -50, 150, 150))
        assert color is not None

    def test_upper_half_used(self, classifier: TeamClassifier) -> None:
        """Top half blue, bottom half red — extracted color should be blue-ish."""
        frame = np.zeros((400, 200, 3), dtype=np.uint8)
        frame[:200, :] = (255, 0, 0)  # blue top
        frame[200:, :] = (0, 0, 255)  # red bottom

        color = classifier.extract_jersey_color(frame, (0, 0, 200, 400))
        assert color is not None
        # The jersey region is the top 50% of the crop (= top 200px).
        # Within that, the upper 50% (top 100px) is what's analysed.
        # Those are all blue, so H should be near 120 (blue hue in OpenCV).
        assert 100 <= color[0] <= 130


# ── Team classification flow ─────────────────────────────────────────

class TestClassifyTeams:
    def test_assigns_two_teams(self, classifier: TeamClassifier) -> None:
        """Blue players on the left, red on the right → two distinct teams."""
        frame = _two_team_frame((255, 0, 0), (0, 0, 255))

        left_tracks = [_make_track(i, (20, 20, 100, 200)) for i in range(3)]
        right_tracks = [_make_track(i + 10, (340, 20, 420, 200)) for i in range(3)]
        tracks = left_tracks + right_tracks

        # Feed several frames so the colour buffer fills up
        for _ in range(5):
            result = classifier.classify_teams(tracks, frame)

        assert classifier.is_fitted
        left_teams = {result[t.track_id] for t in left_tracks}
        right_teams = {result[t.track_id] for t in right_tracks}
        assert len(left_teams) == 1
        assert len(right_teams) == 1
        assert left_teams != right_teams

    def test_not_enough_tracks_defers_fit(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0))
        tracks = [_make_track(1, (50, 50, 200, 300))]
        result = classifier.classify_teams(tracks, frame)
        assert classifier.is_fitted is False
        assert result[1] == -1  # unclassifiable without model

    def test_ball_track_excluded(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0))
        tracks = [
            _make_track(1, (50, 50, 200, 300)),
            TrackedPlayer(
                track_id=BALL_TRACK_ID,
                bbox=(300, 300, 320, 320),
                confidence=0.8,
                center=(310.0, 310.0),
            ),
        ]
        result = classifier.classify_teams(tracks, frame)
        assert BALL_TRACK_ID not in result

    def test_reuses_last_assignment_when_color_missing(
        self, classifier: TeamClassifier
    ) -> None:
        """If extraction fails one frame, the last known team is kept."""
        frame = _two_team_frame((255, 0, 0), (0, 0, 255))
        tracks = [
            _make_track(i, (20, 20, 100, 200)) for i in range(3)
        ] + [
            _make_track(i + 10, (340, 20, 420, 200)) for i in range(3)
        ]
        for _ in range(5):
            classifier.classify_teams(tracks, frame)

        # Now pass a tiny bbox that will fail extraction
        tracks[0] = _make_track(0, (0, 0, 5, 5))
        result = classifier.classify_teams(tracks, frame)
        assert 0 in result
        assert result[0] != -1


# ── Referee detection ────────────────────────────────────────────────

class TestRefereeDetection:
    def test_outlier_color_flagged_as_referee(self, classifier: TeamClassifier) -> None:
        """Blue vs red teams, then introduce a yellow player → referee."""
        blue_frame = _solid_color_frame((255, 0, 0))
        red_frame = _solid_color_frame((0, 0, 255))

        blue_tracks = [_make_track(i, (20, 20, 100, 200)) for i in range(3)]
        red_tracks = [_make_track(i + 10, (20, 20, 100, 200)) for i in range(3)]

        for _ in range(5):
            classifier.classify_teams(blue_tracks, blue_frame)
            classifier.classify_teams(red_tracks, red_frame)

        assert classifier.is_fitted

        # Yellow player (BGR yellow = (0, 255, 255))
        yellow_frame = _solid_color_frame((0, 255, 255))
        referee = [_make_track(99, (20, 20, 100, 200))]
        for _ in range(5):
            result = classifier.classify_teams(referee, yellow_frame)

        assert result.get(99) == -1


# ── get_team_colors ──────────────────────────────────────────────────

class TestGetTeamColors:
    def test_returns_bgr_after_fit(self, classifier: TeamClassifier) -> None:
        frame = _two_team_frame((255, 0, 0), (0, 0, 255))
        tracks = [
            _make_track(i, (20, 20, 100, 200)) for i in range(3)
        ] + [
            _make_track(i + 10, (340, 20, 420, 200)) for i in range(3)
        ]
        for _ in range(5):
            classifier.classify_teams(tracks, frame)

        colors = classifier.get_team_colors()
        assert len(colors) == 2
        for tid, bgr in colors.items():
            assert isinstance(bgr, tuple)
            assert len(bgr) == 3
            assert all(0 <= c <= 255 for c in bgr)


# ── Reset ────────────────────────────────────────────────────────────

class TestReset:
    def test_reset_clears_state(self, classifier: TeamClassifier) -> None:
        frame = _two_team_frame((255, 0, 0), (0, 0, 255))
        tracks = [
            _make_track(i, (20, 20, 100, 200)) for i in range(3)
        ] + [
            _make_track(i + 10, (340, 20, 420, 200)) for i in range(3)
        ]
        for _ in range(5):
            classifier.classify_teams(tracks, frame)

        assert classifier.is_fitted
        classifier.reset()
        assert classifier.is_fitted is False
        assert classifier.get_team_colors() == {}


# ── Edge cases ───────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_tracks(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((0, 0, 0))
        result = classifier.classify_teams([], frame)
        assert result == {}

    def test_inactive_tracks_skipped(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0))
        tp = _make_track(1, (50, 50, 200, 300))
        tp.is_active = False
        result = classifier.classify_teams([tp], frame)
        assert 1 not in result

    def test_skin_tone_frame_returns_none(self, classifier: TeamClassifier) -> None:
        """A frame entirely in the skin-tone HSV range should be masked out."""
        hsv_skin = np.full((300, 200, 3), [15, 100, 150], dtype=np.uint8)
        bgr_skin = cv2.cvtColor(hsv_skin, cv2.COLOR_HSV2BGR)
        color = classifier.extract_jersey_color(bgr_skin, (0, 0, 200, 300))
        assert color is None
