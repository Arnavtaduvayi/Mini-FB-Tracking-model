"""Unit tests for the action classifier module."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pytest

from config import Config
from src.action_classifier import (
    ActionClassifier,
    FormationAnalyzer,
    PlayerAction,
    _SpeedCalibrator,
)
from src.tracking import BALL_TRACK_ID, TrackedPlayer


# ── Helpers ──────────────────────────────────────────────────────────

def _track_with_positions(
    track_id: int,
    positions: list[tuple[float, float]],
) -> TrackedPlayer:
    history: deque[tuple[float, float]] = deque(positions, maxlen=60)
    last = positions[-1] if positions else (0.0, 0.0)
    bbox = (last[0] - 25, last[1] - 50, last[0] + 25, last[1] + 50)
    vx = vy = 0.0
    if len(positions) >= 2:
        vx = positions[-1][0] - positions[-2][0]
        vy = positions[-1][1] - positions[-2][1]
    return TrackedPlayer(
        track_id=track_id, bbox=bbox, confidence=0.9, center=last,
        velocity=(vx, vy), position_history=history, is_active=True,
    )


def _stationary_track(track_id: int = 1) -> TrackedPlayer:
    return _track_with_positions(track_id, [(200.0, 300.0)] * 20)


def _walking_track(track_id: int = 2) -> TrackedPlayer:
    return _track_with_positions(
        track_id, [(100.0 + i * 2.5, 300.0) for i in range(20)],
    )


def _jogging_track(track_id: int = 3) -> TrackedPlayer:
    return _track_with_positions(
        track_id, [(100.0 + i * 7.0, 300.0) for i in range(20)],
    )


def _sprinting_track(track_id: int = 4) -> TrackedPlayer:
    return _track_with_positions(
        track_id, [(100.0 + i * 15.0, 300.0) for i in range(20)],
    )


def _cutting_track(track_id: int = 5) -> TrackedPlayer:
    pts: list[tuple[float, float]] = []
    for i in range(10):
        pts.append((100.0 + i * 8.0, 300.0))
    for i in range(10):
        pts.append((pts[-1][0], 300.0 - (i + 1) * 8.0))
    return _track_with_positions(track_id, pts)


def _backpedaling_track(track_id: int = 6) -> TrackedPlayer:
    pts: list[tuple[float, float]] = []
    for i in range(15):
        pts.append((100.0 + i * 6.0, 300.0))
    last_x = pts[-1][0]
    for i in range(10):
        last_x -= 5.0
        pts.append((last_x, 300.0))
    return _track_with_positions(track_id, pts)


def _ball_track(center: tuple[float, float] = (200.0, 300.0)) -> TrackedPlayer:
    return TrackedPlayer(
        track_id=BALL_TRACK_ID,
        bbox=(center[0] - 5, center[1] - 5, center[0] + 5, center[1] + 5),
        confidence=0.85, center=center,
        position_history=deque([center] * 10, maxlen=60),
        is_active=True,
    )


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def config() -> Config:
    return Config(device="cpu", use_pose_estimation=False)


@pytest.fixture
def classifier(config: Config) -> ActionClassifier:
    return ActionClassifier(config)


# ── PlayerAction dataclass ───────────────────────────────────────────

class TestPlayerAction:
    def test_defaults(self) -> None:
        pa = PlayerAction(primary_action="walking", confidence=0.85)
        assert pa.secondary_action is None
        assert pa.speed_mph is None
        assert pa.is_near_ball is False
        assert pa.distance_to_ball_yards is None
        assert pa.estimated_role is None
        assert pa.role_confidence == 0.0

    def test_immutable(self) -> None:
        pa = PlayerAction(primary_action="jogging", confidence=0.8)
        with pytest.raises(AttributeError):
            pa.confidence = 0.5  # type: ignore[misc]

    def test_with_role(self) -> None:
        pa = PlayerAction(
            primary_action="stationary", confidence=0.9,
            estimated_role="quarterback", role_confidence=0.6,
        )
        assert pa.estimated_role == "quarterback"
        assert pa.role_confidence == 0.6


# ── TIER 1 speed-based ──────────────────────────────────────────────

class TestSpeedClassification:
    def test_stationary(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_stationary_track()], None)
        assert result[1].primary_action == "stationary"
        assert result[1].confidence >= 0.8

    def test_walking(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_walking_track()], None)
        assert result[2].primary_action == "walking"

    def test_jogging(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_jogging_track()], None)
        assert result[3].primary_action == "jogging"

    def test_sprinting(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_sprinting_track()], None)
        assert result[4].primary_action == "sprinting"


# ── TIER 1 special actions ──────────────────────────────────────────

class TestSpecialActions:
    def test_cutting(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_cutting_track()], None)
        assert result[5].primary_action == "cutting"
        assert result[5].secondary_action is not None

    def test_backpedaling(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_backpedaling_track()], None)
        assert result[6].primary_action == "backpedaling"

    def test_converging_on_ball(self, classifier: ActionClassifier) -> None:
        ball = _ball_track((300.0, 300.0))
        ball.position_history = deque([(300.0, 300.0)] * 10, maxlen=60)
        player_pts = [(300.0 + (20 - i) * 15.0, 300.0) for i in range(20)]
        player = _track_with_positions(7, player_pts)
        player.position_history = deque(player_pts, maxlen=60)
        result = classifier.classify([player], ball)
        assert result[7].primary_action == "converging_on_ball"


# ── Ball proximity ───────────────────────────────────────────────────

class TestBallProximity:
    def test_near_ball(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_stationary_track(1)], _ball_track((210.0, 310.0)))
        assert result[1].is_near_ball is True

    def test_far_from_ball(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_stationary_track(1)], _ball_track((900.0, 900.0)))
        assert result[1].is_near_ball is False

    def test_no_ball(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_stationary_track(1)], None)
        assert result[1].is_near_ball is False
        assert result[1].distance_to_ball_yards is None


# ── Unit conversions ─────────────────────────────────────────────────

class TestUnitConversion:
    def test_speed_mph_with_calibration(self, classifier: ActionClassifier) -> None:
        result = classifier.classify(
            [_sprinting_track()], None, pixels_per_yard=10.0,
        )
        mph = result[4].speed_mph
        assert mph is not None
        assert mph > 0

    def test_distance_yards(self, classifier: ActionClassifier) -> None:
        result = classifier.classify(
            [_stationary_track(1)], _ball_track((350.0, 300.0)),
            pixels_per_yard=10.0,
        )
        assert result[1].distance_to_ball_yards is not None
        assert result[1].distance_to_ball_yards == pytest.approx(15.0, abs=1.0)

    def test_no_calibration_leaves_none(self, classifier: ActionClassifier) -> None:
        result = classifier.classify([_walking_track()], None)
        assert result[2].speed_mph is None


# ── Calibrate ────────────────────────────────────────────────────────

class TestCalibrate:
    def test_returns_suggested_thresholds(self) -> None:
        samples = [0.5] * 20 + [3.0] * 30 + [7.0] * 30 + [14.0] * 20
        suggested = ActionClassifier.calibrate(samples, fps=30.0)
        assert "stationary" in suggested
        assert "walking_max" in suggested
        assert "jogging_max" in suggested

    def test_empty_samples(self) -> None:
        result = ActionClassifier.calibrate([], fps=30.0)
        assert result == {}


# ── Auto-calibration ─────────────────────────────────────────────────

class TestAutoCalibration:
    def test_calibrator_activates(self) -> None:
        cal = _SpeedCalibrator(warmup_frames=5)
        for _ in range(6):
            cal.feed([1.0, 3.0, 7.0, 12.0, 15.0])
        assert cal.is_calibrated is True
        assert cal.thresh_stationary > 0.0
        assert cal.thresh_walking_max > cal.thresh_stationary
        assert cal.thresh_jogging_max > cal.thresh_walking_max

    def test_calibrator_not_enough_samples(self) -> None:
        cal = _SpeedCalibrator(warmup_frames=5)
        for _ in range(6):
            cal.feed([1.0])
        assert cal.is_calibrated is False

    def test_classifier_uses_auto_thresholds(self) -> None:
        config = Config(device="cpu", use_pose_estimation=False,
                        calibration_frames=3)
        clf = ActionClassifier(config)
        for _ in range(8):
            clf.classify([
                _stationary_track(1),
                _walking_track(2),
                _jogging_track(3),
                _sprinting_track(4),
                _stationary_track(5),
                _walking_track(6),
            ], None)
        assert clf.is_calibrated is True


# ── Edge cases ───────────────────────────────────────────────────────

class TestEdgeCases:
    def test_short_history(self, classifier: ActionClassifier) -> None:
        tp = _track_with_positions(1, [(100.0, 100.0), (101.0, 100.0)])
        result = classifier.classify([tp], None)
        assert result[1].primary_action == "unknown"

    def test_ball_track_excluded(self, classifier: ActionClassifier) -> None:
        ball = _ball_track()
        result = classifier.classify([ball], ball)
        assert BALL_TRACK_ID not in result

    def test_inactive_track_excluded(self, classifier: ActionClassifier) -> None:
        tp = _stationary_track(1)
        tp.is_active = False
        result = classifier.classify([tp], None)
        assert 1 not in result

    def test_empty_tracks(self, classifier: ActionClassifier) -> None:
        assert classifier.classify([], None) == {}

    def test_multiple_players(self, classifier: ActionClassifier) -> None:
        tracks = [
            _stationary_track(1),
            _walking_track(2),
            _sprinting_track(3),
        ]
        result = classifier.classify(tracks, None)
        assert len(result) == 3
        assert result[1].primary_action == "stationary"
        assert result[2].primary_action == "walking"
        assert result[3].primary_action == "sprinting"


# ── Formation analyser ───────────────────────────────────────────────

class TestFormationAnalyzer:
    def test_find_los(self) -> None:
        xs = [500.0, 502.0, 498.0, 501.0, 505.0, 200.0, 800.0]
        los = FormationAnalyzer._find_los(xs)
        assert los is not None
        assert 495.0 < los < 510.0

    def test_empty_xs(self) -> None:
        assert FormationAnalyzer._find_los([]) is None

    def test_assigns_linemen(self) -> None:
        fa = FormationAnalyzer(pixels_per_yard=10.0)
        tracks = []
        for i in range(5):
            t = _stationary_track(i + 1)
            t.center = (500.0 + i * 5, 300.0)
            t.velocity = (0.0, 0.0)
            tracks.append(t)
        # Add a wide player
        wr = _stationary_track(10)
        wr.center = (700.0, 300.0)
        wr.velocity = (0.0, 0.0)
        tracks.append(wr)

        team_labels = {t.track_id: 0 for t in tracks}
        roles = fa.analyse(tracks, team_labels)

        lineman_count = sum(1 for r, _ in roles.values() if r == "lineman")
        assert lineman_count >= 3


# ── Geometry helpers ─────────────────────────────────────────────────

class TestGeometry:
    def test_angle_between_parallel(self) -> None:
        assert ActionClassifier._angle_between((1, 0), (1, 0)) == pytest.approx(0.0)

    def test_angle_between_perpendicular(self) -> None:
        assert ActionClassifier._angle_between((1, 0), (0, 1)) == pytest.approx(90.0)

    def test_angle_between_opposite(self) -> None:
        assert ActionClassifier._angle_between((1, 0), (-1, 0)) == pytest.approx(180.0)

    def test_angle_between_zero_vector(self) -> None:
        assert ActionClassifier._angle_between((0, 0), (1, 0)) == 0.0

    def test_iou_identical(self) -> None:
        box = (10.0, 10.0, 50.0, 50.0)
        assert ActionClassifier._iou(box, box) == pytest.approx(1.0)

    def test_iou_no_overlap(self) -> None:
        a = (0, 0, 10, 10)
        b = (20, 20, 30, 30)
        assert ActionClassifier._iou(a, b) == pytest.approx(0.0)
