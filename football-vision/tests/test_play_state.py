"""Unit tests for the play state machine and play-by-play logger."""

from __future__ import annotations

import json
import tempfile
from collections import deque
from pathlib import Path

import pytest

from src.action_classifier import PlayerAction
from src.play_state import PlayByPlayLogger, PlayState, PlayStateMachine
from src.tracking import BALL_TRACK_ID, TrackedPlayer


# ── Helpers ──────────────────────────────────────────────────────────

def _make_track(
    track_id: int,
    center: tuple[float, float] = (500.0, 300.0),
    velocity: tuple[float, float] = (0.0, 0.0),
) -> TrackedPlayer:
    return TrackedPlayer(
        track_id=track_id,
        bbox=(center[0] - 25, center[1] - 50, center[0] + 25, center[1] + 50),
        confidence=0.9,
        center=center,
        velocity=velocity,
        position_history=deque([center] * 10, maxlen=60),
        is_active=True,
    )


def _stationary_squad(n: int = 12) -> list[TrackedPlayer]:
    return [_make_track(i, velocity=(0.0, 0.0)) for i in range(1, n + 1)]


def _moving_squad(n: int = 12) -> list[TrackedPlayer]:
    return [_make_track(i, velocity=(8.0, 3.0)) for i in range(1, n + 1)]


# ── PlayState enum ───────────────────────────────────────────────────

class TestPlayState:
    def test_values(self) -> None:
        assert PlayState.PRE_SNAP.value == "PRE_SNAP"
        assert PlayState.LIVE_PLAY.value == "LIVE_PLAY"
        assert PlayState.PLAY_OVER.value == "PLAY_OVER"
        assert PlayState.BETWEEN_PLAYS.value == "BETWEEN_PLAYS"


# ── PlayStateMachine ─────────────────────────────────────────────────

class TestPlayStateMachine:
    def test_initial_state(self) -> None:
        sm = PlayStateMachine()
        assert sm.state == PlayState.BETWEEN_PLAYS
        assert sm.is_live is False

    def test_transition_to_pre_snap(self) -> None:
        sm = PlayStateMachine()
        squad = _stationary_squad(12)
        for i in range(40):
            sm.update(squad, i)
        assert sm.state == PlayState.PRE_SNAP

    def test_snap_detection(self) -> None:
        sm = PlayStateMachine()
        squad = _stationary_squad(12)

        for i in range(40):
            sm.update(squad, i)
        assert sm.state == PlayState.PRE_SNAP

        moving = _moving_squad(12)
        for i in range(40, 50):
            sm.update(moving, i)
        assert sm.state == PlayState.LIVE_PLAY
        assert sm.is_live is True

    def test_too_few_players_no_transition(self) -> None:
        sm = PlayStateMachine()
        few = [_make_track(1), _make_track(2)]
        for i in range(50):
            sm.update(few, i)
        assert sm.state == PlayState.BETWEEN_PLAYS

    def test_frames_in_state(self) -> None:
        sm = PlayStateMachine()
        sm.update(_stationary_squad(), 0)
        sm.update(_stationary_squad(), 1)
        assert sm.frames_in_state == 1


# ── PlayByPlayLogger ─────────────────────────────────────────────────

class TestPlayByPlayLogger:
    def test_initial_empty(self) -> None:
        pbl = PlayByPlayLogger()
        assert pbl.plays == []

    def test_start_and_end_play(self) -> None:
        pbl = PlayByPlayLogger(fps=30.0)
        pbl.on_state_change(PlayState.PRE_SNAP, PlayState.LIVE_PLAY, 100)
        pbl.on_state_change(PlayState.LIVE_PLAY, PlayState.PLAY_OVER, 200)
        assert len(pbl.plays) == 1

        play = pbl.plays[0]
        assert play["play_number"] == 1
        assert play["start_frame"] == 100
        assert play["end_frame"] == 200
        assert play["duration_seconds"] == pytest.approx(100 / 30.0, abs=0.01)

    def test_log_event(self) -> None:
        pbl = PlayByPlayLogger()
        pbl.on_state_change(PlayState.PRE_SNAP, PlayState.LIVE_PLAY, 50)
        pbl.log_event(60, "QB dropped back")
        pbl.on_state_change(PlayState.LIVE_PLAY, PlayState.PLAY_OVER, 100)

        events = pbl.plays[0]["events"]
        assert any("QB dropped back" in e["event"] for e in events)

    def test_no_events_outside_play(self) -> None:
        pbl = PlayByPlayLogger()
        pbl.log_event(10, "random event")
        assert pbl.plays == []

    def test_save_json(self) -> None:
        pbl = PlayByPlayLogger()
        pbl.on_state_change(PlayState.PRE_SNAP, PlayState.LIVE_PLAY, 0)
        pbl.on_state_change(PlayState.LIVE_PLAY, PlayState.PLAY_OVER, 30)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = f.name

        pbl.save(tmp)
        data = json.loads(Path(tmp).read_text())
        assert len(data) == 1
        assert data[0]["play_number"] == 1
        Path(tmp).unlink()

    def test_multiple_plays(self) -> None:
        pbl = PlayByPlayLogger()
        for play_i in range(3):
            start = play_i * 100
            pbl.on_state_change(PlayState.PRE_SNAP, PlayState.LIVE_PLAY, start)
            pbl.on_state_change(PlayState.LIVE_PLAY, PlayState.PLAY_OVER, start + 50)

        assert len(pbl.plays) == 3
        assert pbl.plays[2]["play_number"] == 3

    def test_update_detects_ball_carrier(self) -> None:
        pbl = PlayByPlayLogger()
        pbl.on_state_change(PlayState.PRE_SNAP, PlayState.LIVE_PLAY, 10)

        actions = {
            1: PlayerAction(primary_action="ball_carrier", confidence=0.7),
        }
        ball = _make_track(BALL_TRACK_ID)
        tracks = [_make_track(1)]
        pbl.update(15, actions, ball, tracks, {1: 0})
        pbl.on_state_change(PlayState.LIVE_PLAY, PlayState.PLAY_OVER, 30)

        events = pbl.plays[0]["events"]
        assert any("Ball carried by" in e["event"] for e in events)
        assert pbl.plays[0]["play_type_hint"] == "run"

    def test_update_detects_qb_dropback(self) -> None:
        pbl = PlayByPlayLogger()
        pbl.on_state_change(PlayState.PRE_SNAP, PlayState.LIVE_PLAY, 10)

        actions = {
            5: PlayerAction(primary_action="dropping_back", confidence=0.65),
        }
        pbl.update(15, actions, None, [_make_track(5)], {5: 0})
        pbl.on_state_change(PlayState.LIVE_PLAY, PlayState.PLAY_OVER, 30)

        events = pbl.plays[0]["events"]
        assert any("dropped back" in e["event"] for e in events)
        assert pbl.plays[0]["play_type_hint"] == "pass"

    def test_save_in_progress_play(self) -> None:
        pbl = PlayByPlayLogger()
        pbl.on_state_change(PlayState.PRE_SNAP, PlayState.LIVE_PLAY, 10)
        pbl.log_event(20, "something happened")

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = f.name
        pbl.save(tmp)
        data = json.loads(Path(tmp).read_text())
        assert len(data) == 1
        Path(tmp).unlink()
