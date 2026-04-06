"""Unit tests for the frame annotator module."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
import pytest

from config import Config
from src.action_classifier import PlayerAction
from src.annotator import BALL_TRACK_ID, FrameAnnotator
from src.tracking import TrackedPlayer


# ── Helpers ──────────────────────────────────────────────────────────

def _blank_frame(w: int = 800, h: int = 600) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_track(
    track_id: int,
    bbox: tuple[float, float, float, float] = (100, 100, 200, 250),
    n_history: int = 10,
) -> TrackedPlayer:
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    history: deque[tuple[float, float]] = deque(maxlen=60)
    for i in range(n_history):
        history.append((cx - n_history + i, cy))
    return TrackedPlayer(
        track_id=track_id, bbox=bbox, confidence=0.9,
        center=(cx, cy), position_history=history, is_active=True,
    )


def _ball_track() -> TrackedPlayer:
    return TrackedPlayer(
        track_id=BALL_TRACK_ID,
        bbox=(395, 295, 405, 305),
        confidence=0.8,
        center=(400.0, 300.0),
        position_history=deque([(400.0, 300.0)] * 5, maxlen=60),
        is_active=True,
    )


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def config() -> Config:
    return Config(device="cpu")


@pytest.fixture
def annotator(config: Config) -> FrameAnnotator:
    return FrameAnnotator(config)


# ── Basic drawing ────────────────────────────────────────────────────

class TestAnnotate:
    def test_returns_same_shape(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        tracks = [_make_track(1), _make_track(2, (300, 100, 400, 250))]
        result = annotator.annotate(frame, tracks)
        assert result.shape == frame.shape

    def test_modifies_frame(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        original = frame.copy()
        tracks = [_make_track(1)]
        annotator.annotate(frame, tracks, team_labels={1: 0})
        assert not np.array_equal(frame, original)

    def test_empty_tracks(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        result = annotator.annotate(frame, [])
        assert result.shape == frame.shape

    def test_with_team_labels(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        tracks = [_make_track(1), _make_track(2, (300, 100, 400, 250))]
        result = annotator.annotate(
            frame, tracks, team_labels={1: 0, 2: 1},
        )
        assert result.shape == frame.shape

    def test_with_actions(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        tracks = [_make_track(1)]
        actions = {
            1: PlayerAction(
                primary_action="sprinting", confidence=0.85,
                speed_mph=12.5, is_near_ball=True,
            ),
        }
        result = annotator.annotate(
            frame, tracks, team_labels={1: 0}, actions=actions,
        )
        assert result.shape == frame.shape

    def test_with_ball(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        tracks = [_make_track(1)]
        ball = _ball_track()
        result = annotator.annotate(
            frame, tracks, ball_track=ball,
        )
        assert result.shape == frame.shape


# ── Ball marker ──────────────────────────────────────────────────────

class TestBallMarker:
    def test_ball_drawn(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        original = frame.copy()
        ball = _ball_track()
        annotator.annotate(frame, [], ball_track=ball)
        assert not np.array_equal(frame, original)


# ── Legend ───────────────────────────────────────────────────────────

class TestLegend:
    def test_legend_pixels_change(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        tracks = [_make_track(1), _make_track(2, (300, 100, 400, 250))]
        annotator.annotate(frame, tracks, team_labels={1: 0, 2: 1})
        top_left = frame[5:50, 5:150]
        assert top_left.sum() > 0

    def test_legend_disabled(self, config: Config) -> None:
        config.show_legend = False
        ann = FrameAnnotator(config)
        frame = _blank_frame()
        frame_before = frame.copy()
        ann.annotate(frame, [], team_labels={})
        top_left = frame[5:50, 5:150]
        top_left_before = frame_before[5:50, 5:150]
        np.testing.assert_array_equal(top_left, top_left_before)


# ── Frame info ───────────────────────────────────────────────────────

class TestFrameInfo:
    def test_frame_number_drawn(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        annotator.annotate(frame, [], frame_number=42)
        top_right = frame[5:30, 600:]
        assert top_right.sum() > 0


# ── Mini-map ─────────────────────────────────────────────────────────

class TestMinimap:
    def test_minimap_rendered(self, annotator: FrameAnnotator) -> None:
        frame = _blank_frame()
        field_pos = {1: (50.0, 26.0), 2: (30.0, 10.0)}
        annotator.annotate(
            frame, [_make_track(1), _make_track(2, (300, 100, 400, 250))],
            team_labels={1: 0, 2: 1},
            field_positions=field_pos,
        )
        h, w = frame.shape[:2]
        mw, mh = annotator.config.minimap_width, annotator.config.minimap_height
        bottom_right = frame[h - mh - 15: h - 5, w - mw - 15: w - 5]
        assert bottom_right.sum() > 0

    def test_minimap_disabled(self, config: Config) -> None:
        config.show_minimap = False
        ann = FrameAnnotator(config)
        frame = _blank_frame()
        field_pos = {1: (50.0, 26.0)}
        ann.annotate(
            frame, [_make_track(1)], field_positions=field_pos,
        )
        h, w = frame.shape[:2]
        mw, mh = config.minimap_width, config.minimap_height
        bottom_right = frame[h - mh - 5:, w - mw - 5:]
        assert bottom_right.sum() == 0

    def test_minimap_without_field_positions(
        self, annotator: FrameAnnotator
    ) -> None:
        frame = _blank_frame()
        annotator.annotate(frame, [_make_track(1)])
        h, w = frame.shape[:2]
        mw, mh = annotator.config.minimap_width, annotator.config.minimap_height
        bottom_right = frame[h - mh - 5:, w - mw - 5:]
        assert bottom_right.sum() == 0


# ── set_team_colors ──────────────────────────────────────────────────

class TestSetTeamColors:
    def test_custom_colors_applied(self, annotator: FrameAnnotator) -> None:
        annotator.set_team_colors({0: (0, 255, 0), 1: (255, 0, 0)})
        assert annotator._team_colors[0] == (0, 255, 0)
        assert annotator._team_colors[1] == (255, 0, 0)


# ── Toggle flags ─────────────────────────────────────────────────────

class TestToggles:
    def test_trails_disabled(self, config: Config) -> None:
        config.show_trails = False
        ann = FrameAnnotator(config)
        frame = _blank_frame()
        ann.annotate(frame, [_make_track(1)], team_labels={1: 0})
        assert frame.shape == (600, 800, 3)

    def test_actions_disabled(self, config: Config) -> None:
        config.show_actions = False
        ann = FrameAnnotator(config)
        frame = _blank_frame()
        actions = {
            1: PlayerAction(primary_action="jogging", confidence=0.8),
        }
        ann.annotate(
            frame, [_make_track(1)], team_labels={1: 0}, actions=actions,
        )
        assert frame.shape == (600, 800, 3)
