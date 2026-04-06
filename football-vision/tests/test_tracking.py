"""Unit tests for the multi-object tracking module."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from config import Config
from src.detection import Detection
from src.tracking import (
    BALL_TRACK_ID,
    HISTORY_MAXLEN,
    VELOCITY_WINDOW,
    PlayerTracker,
    TrackedPlayer,
)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def config() -> Config:
    return Config(device="cpu", confidence_threshold=0.25, max_track_age=10)


@pytest.fixture
def tracker(config: Config) -> PlayerTracker:
    return PlayerTracker(config)


def _make_person(
    x1: float, y1: float, x2: float, y2: float, conf: float = 0.9
) -> Detection:
    return Detection(bbox=(x1, y1, x2, y2), confidence=conf, class_id=0, class_name="person")


def _make_ball(
    x1: float, y1: float, x2: float, y2: float, conf: float = 0.85
) -> Detection:
    return Detection(bbox=(x1, y1, x2, y2), confidence=conf, class_id=32, class_name="sports ball")


FRAME_SHAPE = (1080, 1920, 3)


# ── TrackedPlayer dataclass ──────────────────────────────────────────

class TestTrackedPlayer:

    def test_defaults(self) -> None:
        tp = TrackedPlayer(
            track_id=1,
            bbox=(0, 0, 50, 100),
            confidence=0.9,
            center=(25.0, 50.0),
        )
        assert tp.velocity == (0.0, 0.0)
        assert tp.is_active is True
        assert isinstance(tp.position_history, deque)
        assert tp.position_history.maxlen == HISTORY_MAXLEN

    def test_mutable_history(self) -> None:
        tp = TrackedPlayer(
            track_id=2,
            bbox=(0, 0, 10, 10),
            confidence=0.5,
            center=(5.0, 5.0),
        )
        tp.position_history.append((5.0, 5.0))
        tp.position_history.append((6.0, 6.0))
        assert len(tp.position_history) == 2


# ── Tracker initialisation ───────────────────────────────────────────

class TestTrackerInit:

    def test_no_tracks_initially(self, tracker: PlayerTracker) -> None:
        assert tracker.get_all_active_tracks() == []

    def test_get_track_returns_none(self, tracker: PlayerTracker) -> None:
        assert tracker.get_track(999) is None
        assert tracker.get_track(BALL_TRACK_ID) is None


# ── Basic tracking ───────────────────────────────────────────────────

class TestBasicTracking:

    def test_single_detection_creates_track(self, tracker: PlayerTracker) -> None:
        persons = [_make_person(100, 100, 200, 300)]
        active = tracker.update(persons, [], FRAME_SHAPE)
        assert len(active) == 1
        assert active[0].is_active is True
        assert active[0].track_id >= 0

    def test_track_persists_across_frames(self, tracker: PlayerTracker) -> None:
        for i in range(5):
            x = 100 + i * 5
            persons = [_make_person(x, 100, x + 100, 300)]
            active = tracker.update(persons, [], FRAME_SHAPE)

        assert len(active) == 1
        tp = active[0]
        assert len(tp.position_history) == 5

    def test_multiple_detections(self, tracker: PlayerTracker) -> None:
        persons = [
            _make_person(100, 100, 200, 300),
            _make_person(400, 100, 500, 300),
            _make_person(700, 100, 800, 300),
        ]
        active = tracker.update(persons, [], FRAME_SHAPE)
        assert len(active) == 3

        ids = {t.track_id for t in active}
        assert len(ids) == 3

    def test_no_detections_marks_inactive(self, tracker: PlayerTracker) -> None:
        tracker.update([_make_person(100, 100, 200, 300)], [], FRAME_SHAPE)
        active = tracker.update([], [], FRAME_SHAPE)
        assert len(active) == 0

    def test_empty_persons_and_balls(self, tracker: PlayerTracker) -> None:
        active = tracker.update([], [], FRAME_SHAPE)
        assert active == []


# ── Ball tracking ────────────────────────────────────────────────────

class TestBallTracking:

    def test_ball_tracked_with_special_id(self, tracker: PlayerTracker) -> None:
        balls = [_make_ball(500, 400, 520, 420)]
        active = tracker.update([], balls, FRAME_SHAPE)
        ball_tracks = [t for t in active if t.track_id == BALL_TRACK_ID]
        assert len(ball_tracks) == 1
        assert ball_tracks[0].is_active is True

    def test_ball_highest_confidence_chosen(self, tracker: PlayerTracker) -> None:
        balls = [
            _make_ball(500, 400, 520, 420, conf=0.6),
            _make_ball(600, 400, 620, 420, conf=0.95),
        ]
        tracker.update([], balls, FRAME_SHAPE)
        bt = tracker.get_track(BALL_TRACK_ID)
        assert bt is not None
        assert bt.confidence == 0.95

    def test_ball_inactive_when_missing(self, tracker: PlayerTracker) -> None:
        tracker.update([], [_make_ball(500, 400, 520, 420)], FRAME_SHAPE)
        tracker.update([], [], FRAME_SHAPE)
        bt = tracker.get_track(BALL_TRACK_ID)
        assert bt is not None
        assert bt.is_active is False


# ── Velocity computation ─────────────────────────────────────────────

class TestVelocity:

    def test_velocity_zero_on_first_frame(self, tracker: PlayerTracker) -> None:
        tracker.update([_make_person(100, 100, 200, 200)], [], FRAME_SHAPE)
        active = tracker.get_all_active_tracks()
        assert active[0].velocity == (0.0, 0.0)

    def test_velocity_computed_after_motion(self, tracker: PlayerTracker) -> None:
        for i in range(VELOCITY_WINDOW + 1):
            x = 100 + i * 10
            tracker.update([_make_person(x, 100, x + 100, 200)], [], FRAME_SHAPE)

        active = tracker.get_all_active_tracks()
        assert len(active) == 1
        vx, vy = active[0].velocity
        assert vx > 0
        assert abs(vy) < 1.0

    def test_static_object_velocity_near_zero(self, tracker: PlayerTracker) -> None:
        for _ in range(10):
            tracker.update([_make_person(300, 300, 400, 400)], [], FRAME_SHAPE)

        active = tracker.get_all_active_tracks()
        vx, vy = active[0].velocity
        assert abs(vx) < 1e-6
        assert abs(vy) < 1e-6


# ── Reset ────────────────────────────────────────────────────────────

class TestReset:

    def test_reset_clears_all(self, tracker: PlayerTracker) -> None:
        tracker.update([_make_person(100, 100, 200, 300)], [_make_ball(50, 50, 70, 70)], FRAME_SHAPE)
        assert len(tracker.get_all_active_tracks()) > 0

        tracker.reset()
        assert tracker.get_all_active_tracks() == []
        assert tracker.get_track(BALL_TRACK_ID) is None

    def test_tracks_resume_after_reset(self, tracker: PlayerTracker) -> None:
        tracker.update([_make_person(100, 100, 200, 300)], [], FRAME_SHAPE)
        tracker.reset()
        active = tracker.update([_make_person(100, 100, 200, 300)], [], FRAME_SHAPE)
        assert len(active) == 1


# ── Camera-cut detection ─────────────────────────────────────────────

class TestCameraCut:

    def test_large_displacement_triggers_reset(self, tracker: PlayerTracker) -> None:
        persons_a = [
            _make_person(100, 100, 200, 200),
            _make_person(300, 100, 400, 200),
            _make_person(500, 100, 600, 200),
            _make_person(700, 100, 800, 200),
        ]
        tracker.update(persons_a, [], FRAME_SHAPE)
        old_ids = {t.track_id for t in tracker.get_all_active_tracks()}

        persons_b = [
            _make_person(1100, 700, 1200, 800),
            _make_person(1300, 700, 1400, 800),
            _make_person(1500, 700, 1600, 800),
            _make_person(1700, 700, 1800, 800),
        ]
        tracker.update(persons_b, [], FRAME_SHAPE)
        new_ids = {t.track_id for t in tracker.get_all_active_tracks()}

        assert old_ids != new_ids

    def test_small_displacement_no_reset(self, tracker: PlayerTracker) -> None:
        persons_a = [
            _make_person(100, 100, 200, 200),
            _make_person(300, 100, 400, 200),
            _make_person(500, 100, 600, 200),
        ]
        tracker.update(persons_a, [], FRAME_SHAPE)
        ids_a = {t.track_id for t in tracker.get_all_active_tracks()}

        persons_b = [
            _make_person(105, 102, 205, 202),
            _make_person(305, 102, 405, 202),
            _make_person(505, 102, 605, 202),
        ]
        tracker.update(persons_b, [], FRAME_SHAPE)
        ids_b = {t.track_id for t in tracker.get_all_active_tracks()}

        assert ids_a == ids_b
