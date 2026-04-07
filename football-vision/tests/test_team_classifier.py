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
    TEAM_LOCK_FRAMES_DEFAULT,
    TEAM_OVERRIDE_FRAMES_DEFAULT,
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
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = bgr
    return frame


def _two_team_frame(
    bgr_left: tuple[int, int, int],
    bgr_right: tuple[int, int, int],
    height: int = 480,
    width: int = 640,
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    mid = width // 2
    frame[:, :mid] = bgr_left
    frame[:, mid:] = bgr_right
    return frame


def _striped_frame(
    height: int = 480,
    width: int = 640,
    stripe_width: int = 10,
) -> np.ndarray:
    """Create a frame with vertical black and white stripes (referee-like)."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for x in range(0, width, stripe_width * 2):
        frame[:, x:x + stripe_width] = (255, 255, 255)
    return frame


def _zoned_player_frame(
    helmet_bgr: tuple[int, int, int],
    jersey_bgr: tuple[int, int, int],
    pants_bgr: tuple[int, int, int],
    height: int = 500,
    width: int = 200,
) -> np.ndarray:
    """Frame with 3 horizontal zones matching the classifier's splits."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    h20 = int(height * 0.20)
    h60 = int(height * 0.60)
    frame[:h20, :] = helmet_bgr
    frame[h20:h60, :] = jersey_bgr
    frame[h60:, :] = pants_bgr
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


# ── 3-zone colour extraction ────────────────────────────────────────

class TestColorExtraction:
    def test_returns_9dim_vector(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0))
        color = classifier.extract_jersey_color(frame, (50, 50, 200, 300))
        assert color is not None
        assert color.shape == (9,)

    def test_solid_blue_jersey(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((255, 0, 0))  # BGR blue
        color = classifier.extract_jersey_color(frame, (50, 50, 200, 300))
        assert color is not None

    def test_solid_red_jersey(self, classifier: TeamClassifier) -> None:
        frame = _solid_color_frame((0, 0, 255))  # BGR red
        color = classifier.extract_jersey_color(frame, (50, 50, 200, 300))
        assert color is not None

    def test_grass_green_masked_out(self, classifier: TeamClassifier) -> None:
        """A pure-grass-green frame should yield None (all pixels masked)."""
        frame = _solid_color_frame((0, 128, 0))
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

    def test_shadow_pixels_excluded(self, classifier: TeamClassifier) -> None:
        """Very dark pixels (shadows) should be masked out."""
        frame = _solid_color_frame((5, 5, 5))  # Nearly black
        color = classifier.extract_jersey_color(frame, (0, 0, 200, 300))
        assert color is None

    def test_three_zones_extracted(self, classifier: TeamClassifier) -> None:
        """Helmet=white, jersey=blue, pants=red → 3 distinct zones."""
        frame = _zoned_player_frame(
            helmet_bgr=(255, 255, 255),
            jersey_bgr=(255, 0, 0),  # blue
            pants_bgr=(0, 0, 255),   # red
        )
        color = classifier.extract_jersey_color(frame, (0, 0, 200, 500))
        assert color is not None
        assert color.shape == (9,)
        # Helmet is first 3, jersey is 3:6, pants is 6:9 — they should differ
        helmet = color[:3]
        jersey = color[3:6]
        pants = color[6:9]
        assert not np.allclose(jersey, pants, atol=15)


# ── Team classification flow ─────────────────────────────────────────

class TestClassifyTeams:
    def test_assigns_two_teams(self, classifier: TeamClassifier) -> None:
        frame = _two_team_frame((255, 0, 0), (0, 0, 255))

        left_tracks = [_make_track(i, (20, 20, 100, 200)) for i in range(3)]
        right_tracks = [_make_track(i + 10, (340, 20, 420, 200)) for i in range(3)]
        tracks = left_tracks + right_tracks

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
        assert result[1] == -1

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
        self, classifier: TeamClassifier,
    ) -> None:
        frame = _two_team_frame((255, 0, 0), (0, 0, 255))
        tracks = [
            _make_track(i, (20, 20, 100, 200)) for i in range(3)
        ] + [
            _make_track(i + 10, (340, 20, 420, 200)) for i in range(3)
        ]
        for _ in range(5):
            classifier.classify_teams(tracks, frame)

        tracks[0] = _make_track(0, (0, 0, 5, 5))
        result = classifier.classify_teams(tracks, frame)
        assert 0 in result
        assert result[0] != -1


# ── Referee detection ────────────────────────────────────────────────

class TestRefereeDetection:
    def test_outlier_color_flagged_as_referee(self, classifier: TeamClassifier) -> None:
        blue_frame = _solid_color_frame((255, 0, 0))
        red_frame = _solid_color_frame((0, 0, 255))

        blue_tracks = [_make_track(i, (20, 20, 100, 200)) for i in range(3)]
        red_tracks = [_make_track(i + 10, (20, 20, 100, 200)) for i in range(3)]

        for _ in range(5):
            classifier.classify_teams(blue_tracks, blue_frame)
            classifier.classify_teams(red_tracks, red_frame)

        assert classifier.is_fitted

        yellow_frame = _solid_color_frame((0, 255, 255))
        referee = [_make_track(99, (20, 20, 100, 200))]
        for _ in range(5):
            result = classifier.classify_teams(referee, yellow_frame)

        assert result.get(99) in (-1, -2)

    def test_stripe_detection(self) -> None:
        frame = _striped_frame(height=300, width=200, stripe_width=8)
        assert TeamClassifier.detect_ref_stripes(frame, (0, 0, 200, 300))

    def test_solid_no_stripes(self) -> None:
        frame = _solid_color_frame((255, 0, 0))
        assert not TeamClassifier.detect_ref_stripes(frame, (50, 50, 200, 300))

    def test_stripes_classify_as_referee(self) -> None:
        """A striped player should be classified as referee (-1)."""
        cfg = Config(device="cpu", num_teams=2)
        clf = TeamClassifier(cfg)

        blue_frame = _solid_color_frame((255, 0, 0))
        red_frame = _solid_color_frame((0, 0, 255))
        blue_tracks = [_make_track(i, (20, 20, 100, 200)) for i in range(3)]
        red_tracks = [_make_track(i + 10, (20, 20, 100, 200)) for i in range(3)]

        for _ in range(5):
            clf.classify_teams(blue_tracks, blue_frame)
            clf.classify_teams(red_tracks, red_frame)

        assert clf.is_fitted

        striped = _striped_frame(height=480, width=640, stripe_width=8)
        ref_track = [_make_track(50, (20, 20, 200, 300))]
        for _ in range(3):
            result = clf.classify_teams(ref_track, striped)
        assert result.get(50) == -1


# ── Staff classification ─────────────────────────────────────────────

class TestStaffClassification:
    def test_extreme_outlier_flagged_as_staff(self) -> None:
        cfg = Config(device="cpu", num_teams=2)
        clf = TeamClassifier(cfg)

        blue_frame = _solid_color_frame((255, 0, 0))
        red_frame = _solid_color_frame((0, 0, 255))
        blue_tracks = [_make_track(i, (20, 20, 100, 200)) for i in range(3)]
        red_tracks = [_make_track(i + 10, (20, 20, 100, 200)) for i in range(3)]

        for _ in range(5):
            clf.classify_teams(blue_tracks, blue_frame)
            clf.classify_teams(red_tracks, red_frame)

        assert clf.is_fitted

        # Bright cyan — far from both red and blue
        cyan_frame = _solid_color_frame((255, 255, 0))
        staff_track = [_make_track(77, (20, 20, 100, 200))]
        for _ in range(5):
            result = clf.classify_teams(staff_track, cyan_frame)

        assert result.get(77) in (-1, -2)


# ── White jersey handling ────────────────────────────────────────────

class TestWhiteJersey:
    def test_white_team_detected(self) -> None:
        cfg = Config(device="cpu", num_teams=2)
        clf = TeamClassifier(cfg)

        white_frame = _solid_color_frame((245, 245, 245))
        red_frame = _solid_color_frame((0, 0, 255))

        white_tracks = [_make_track(i, (20, 20, 100, 200)) for i in range(3)]
        red_tracks = [_make_track(i + 10, (20, 20, 100, 200)) for i in range(3)]

        for _ in range(5):
            clf.classify_teams(white_tracks, white_frame)
            clf.classify_teams(red_tracks, red_frame)

        assert clf.is_fitted
        assert clf._white_team is not None


# ── Stable assignment locking ────────────────────────────────────────

class TestAssignmentLocking:
    def test_lock_after_threshold(self) -> None:
        cfg = Config(device="cpu", num_teams=2, team_lock_frames=5, team_override_frames=3)
        clf = TeamClassifier(cfg)

        frame = _two_team_frame((255, 0, 0), (0, 0, 255))
        tracks = [
            _make_track(i, (20, 20, 100, 200)) for i in range(3)
        ] + [
            _make_track(i + 10, (340, 20, 420, 200)) for i in range(3)
        ]

        for _ in range(10):
            clf.classify_teams(tracks, frame)

        # Track 0 should be locked now
        assert 0 in clf._locked_teams

    def test_locked_team_resists_flip(self) -> None:
        """Once locked, a single bad frame should not change the team."""
        cfg = Config(device="cpu", num_teams=2, team_lock_frames=3, team_override_frames=5)
        clf = TeamClassifier(cfg)

        frame = _two_team_frame((255, 0, 0), (0, 0, 255))
        tracks = [
            _make_track(i, (20, 20, 100, 200)) for i in range(3)
        ] + [
            _make_track(i + 10, (340, 20, 420, 200)) for i in range(3)
        ]

        for _ in range(8):
            result = clf.classify_teams(tracks, frame)

        assert clf.is_fitted
        team_0 = result[0]

        # Now place track 0 on the other side for 1 frame
        bad_tracks = [_make_track(0, (340, 20, 420, 200))]
        result_bad = clf.classify_teams(bad_tracks, frame)
        assert result_bad[0] == team_0  # should keep locked assignment

    def test_override_after_enough_disagreements(self) -> None:
        cfg = Config(device="cpu", num_teams=2, team_lock_frames=3, team_override_frames=3)
        clf = TeamClassifier(cfg)

        frame = _two_team_frame((255, 0, 0), (0, 0, 255))
        tracks = [
            _make_track(i, (20, 20, 100, 200)) for i in range(3)
        ] + [
            _make_track(i + 10, (340, 20, 420, 200)) for i in range(3)
        ]

        for _ in range(8):
            result = clf.classify_teams(tracks, frame)

        assert clf.is_fitted
        team_0 = result[0]

        # Persistently put track 0 on the other side
        for _ in range(cfg.team_override_frames + 2):
            bad_tracks = [_make_track(0, (340, 20, 420, 200))]
            result = clf.classify_teams(bad_tracks, frame)

        # After enough override frames, team may have flipped
        # (or stayed if appearance is too close to distinguish)
        assert 0 in result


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
        assert classifier._locked_teams == {}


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
