"""Play state machine and play-by-play logger for football analysis.

Tracks the overall play state (PRE_SNAP → LIVE_PLAY → PLAY_OVER →
BETWEEN_PLAYS) and logs key events per play.
"""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.tracking import BALL_TRACK_ID, TrackedPlayer

if TYPE_CHECKING:
    from src.action_classifier import PlayerAction

logger = logging.getLogger(__name__)

_SNAP_MOTION_FRACTION = 0.60
_SNAP_WINDOW = 5
_PLAY_OVER_DECEL_FRACTION = 0.70
_PLAY_OVER_MIN_DURATION = 15
_BETWEEN_PLAYS_SETTLE = 30
_PRE_SNAP_STATIONARY_FRACTION = 0.60
_PRE_SNAP_MIN_PLAYERS = 8


class PlayState(Enum):
    """Current phase of a football play."""

    PRE_SNAP = "PRE_SNAP"
    LIVE_PLAY = "LIVE_PLAY"
    PLAY_OVER = "PLAY_OVER"
    BETWEEN_PLAYS = "BETWEEN_PLAYS"


class PlayStateMachine:
    """Track the overall play state across frames.

    The state machine observes player motion patterns to detect snap
    events, play endings, and formation setups.

    Parameters:
        fps: Video frame rate (used for duration calculations).
    """

    def __init__(self, fps: float = 30.0) -> None:
        self.state: PlayState = PlayState.BETWEEN_PLAYS
        self._fps = fps
        self._frame_idx: int = 0
        self._state_entered_frame: int = 0

        self._prev_speeds: dict[int, float] = {}
        self._stationary_fractions: deque[float] = deque(maxlen=_SNAP_WINDOW)
        self._moving_fractions: deque[float] = deque(maxlen=_SNAP_WINDOW)

    @property
    def is_live(self) -> bool:
        return self.state == PlayState.LIVE_PLAY

    @property
    def frames_in_state(self) -> int:
        return self._frame_idx - self._state_entered_frame

    def update(
        self,
        tracks: list[TrackedPlayer],
        frame_idx: int,
    ) -> PlayState:
        """Observe one frame and potentially transition state.

        Args:
            tracks:    Active player tracks for this frame.
            frame_idx: Current frame index.

        Returns:
            The current :class:`PlayState`.
        """
        self._frame_idx = frame_idx
        players = [
            t for t in tracks
            if t.track_id != BALL_TRACK_ID and t.is_active
        ]

        if len(players) < 3:
            return self.state

        speeds = {t.track_id: math.hypot(*t.velocity) for t in players}
        n = len(speeds)

        stationary_frac = sum(1 for s in speeds.values() if s < 1.5) / n
        moving_frac = sum(1 for s in speeds.values() if s > 3.0) / n

        self._stationary_fractions.append(stationary_frac)
        self._moving_fractions.append(moving_frac)

        # Average deceleration
        decel_count = 0
        for tid, spd in speeds.items():
            prev = self._prev_speeds.get(tid)
            if prev is not None and prev > 3.0 and spd < prev * 0.6:
                decel_count += 1
        decel_frac = decel_count / n if n > 0 else 0.0

        self._prev_speeds = speeds

        if self.state == PlayState.BETWEEN_PLAYS:
            self._check_pre_snap(stationary_frac, n)
        elif self.state == PlayState.PRE_SNAP:
            self._check_snap(moving_frac, stationary_frac)
        elif self.state == PlayState.LIVE_PLAY:
            self._check_play_over(decel_frac, stationary_frac)
        elif self.state == PlayState.PLAY_OVER:
            self._check_between_plays()

        return self.state

    def _transition(self, new_state: PlayState) -> None:
        logger.info(
            "Play state: %s → %s at frame %d",
            self.state.value, new_state.value, self._frame_idx,
        )
        self.state = new_state
        self._state_entered_frame = self._frame_idx

    def _check_pre_snap(self, stationary_frac: float, n: int) -> None:
        if n >= _PRE_SNAP_MIN_PLAYERS and stationary_frac >= _PRE_SNAP_STATIONARY_FRACTION:
            if self.frames_in_state > _BETWEEN_PLAYS_SETTLE:
                self._transition(PlayState.PRE_SNAP)

    def _check_snap(self, moving_frac: float, stationary_frac: float) -> None:
        if len(self._moving_fractions) >= _SNAP_WINDOW:
            recent_moving = list(self._moving_fractions)[-_SNAP_WINDOW:]
            if any(m >= _SNAP_MOTION_FRACTION for m in recent_moving):
                self._transition(PlayState.LIVE_PLAY)
                return

        if stationary_frac < 0.3 and self.frames_in_state > 3:
            self._transition(PlayState.BETWEEN_PLAYS)

    def _check_play_over(self, decel_frac: float, stationary_frac: float) -> None:
        if self.frames_in_state < _PLAY_OVER_MIN_DURATION:
            return
        if decel_frac >= _PLAY_OVER_DECEL_FRACTION or stationary_frac > 0.65:
            self._transition(PlayState.PLAY_OVER)

    def _check_between_plays(self) -> None:
        if self.frames_in_state > _BETWEEN_PLAYS_SETTLE:
            self._transition(PlayState.BETWEEN_PLAYS)


# ── Play-by-play logger ──────────────────────────────────────────────

class PlayByPlayLogger:
    """Record events during each play and write a play-by-play log.

    Events are accumulated from snap to play-over, then the play is
    finalized and appended to the log.
    """

    def __init__(self, fps: float = 30.0) -> None:
        self._fps = fps
        self._plays: list[dict[str, Any]] = []
        self._current_play: dict[str, Any] | None = None

    @property
    def plays(self) -> list[dict[str, Any]]:
        return list(self._plays)

    def on_state_change(
        self,
        old_state: PlayState,
        new_state: PlayState,
        frame_idx: int,
    ) -> None:
        """Notify the logger of a play state transition."""
        if new_state == PlayState.LIVE_PLAY:
            self._start_play(frame_idx)
        elif old_state == PlayState.LIVE_PLAY and new_state == PlayState.PLAY_OVER:
            self._end_play(frame_idx)

    def log_event(self, frame_idx: int, event: str) -> None:
        """Record an event during the current play."""
        if self._current_play is None:
            return
        self._current_play["events"].append({
            "frame": frame_idx,
            "timestamp": round(frame_idx / self._fps, 2),
            "event": event,
        })

    def update(
        self,
        frame_idx: int,
        actions: dict[int, PlayerAction],
        ball_track: TrackedPlayer | None,
        tracks: list[TrackedPlayer],
        team_labels: dict[int, int],
    ) -> None:
        """Observe one frame during a live play and log notable events."""
        if self._current_play is None:
            return

        for tid, pa in actions.items():
            if pa.primary_action == "dropping_back" and "qb_dropback" not in self._current_play.get("_seen", set()):
                self.log_event(frame_idx, f"QB #{tid} dropped back")
                self._current_play.setdefault("_seen", set()).add("qb_dropback")
                self._current_play["play_type_hint"] = "pass"

            if pa.primary_action == "throwing":
                key = f"throw_{tid}"
                if key not in self._current_play.get("_seen", set()):
                    self.log_event(frame_idx, f"Pass thrown by #{tid} at frame {frame_idx}")
                    self._current_play.setdefault("_seen", set()).add(key)
                    self._current_play["play_type_hint"] = "pass"

            if pa.primary_action == "ball_carrier":
                key = f"carrier_{tid}"
                if key not in self._current_play.get("_seen", set()):
                    self.log_event(frame_idx, f"Ball carried by #{tid}")
                    self._current_play.setdefault("_seen", set()).add(key)
                    if self._current_play.get("play_type_hint") is None:
                        self._current_play["play_type_hint"] = "run"

            if pa.primary_action == "fallen":
                key = f"tackle_{tid}"
                if key not in self._current_play.get("_seen", set()):
                    self.log_event(frame_idx, f"Tackle / down at frame {frame_idx} (#{tid})")
                    self._current_play.setdefault("_seen", set()).add(key)

    def _start_play(self, frame_idx: int) -> None:
        self._current_play = {
            "play_number": len(self._plays) + 1,
            "start_frame": frame_idx,
            "start_time": round(frame_idx / self._fps, 2),
            "end_frame": None,
            "end_time": None,
            "duration_seconds": None,
            "play_type_hint": None,
            "events": [],
        }
        self.log_event(frame_idx, "Snap")
        logger.info("Play %d started at frame %d.", self._current_play["play_number"], frame_idx)

    def _end_play(self, frame_idx: int) -> None:
        if self._current_play is None:
            return

        self._current_play["end_frame"] = frame_idx
        self._current_play["end_time"] = round(frame_idx / self._fps, 2)
        self._current_play["duration_seconds"] = round(
            (frame_idx - self._current_play["start_frame"]) / self._fps, 2,
        )
        self.log_event(frame_idx, "Play over")

        # Remove internal tracking set before saving
        self._current_play.pop("_seen", None)

        self._plays.append(self._current_play)
        logger.info(
            "Play %d ended at frame %d (%.1fs, type=%s).",
            self._current_play["play_number"],
            frame_idx,
            self._current_play["duration_seconds"],
            self._current_play.get("play_type_hint", "unknown"),
        )
        self._current_play = None

    def save(self, path: str | Path) -> None:
        """Write all plays to a JSON file."""
        # Finalize any in-progress play
        if self._current_play is not None:
            self._current_play.pop("_seen", None)
            self._plays.append(self._current_play)
            self._current_play = None

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self._plays, indent=2))
        logger.info("Play-by-play log saved to %s (%d plays).", p, len(self._plays))
