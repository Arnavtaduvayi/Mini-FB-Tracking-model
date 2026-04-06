"""Draw bounding boxes, labels, trails, and a mini-map on video frames.

Uses supervision annotators (``BoxAnnotator``, ``LabelAnnotator``,
``TraceAnnotator``) for the core overlays and raw OpenCV drawing for
the ball marker, legend, frame counter, and mini-map.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import cv2
import numpy as np
import supervision as sv

from src.tracking import BALL_TRACK_ID, TrackedPlayer

if TYPE_CHECKING:
    from config import Config
    from src.action_classifier import PlayerAction

logger = logging.getLogger(__name__)

# ── Colour constants (BGR) ────────────────────────────────────────────

_TEAM_DEFAULTS_BGR: dict[int, tuple[int, int, int]] = {
    0: (51, 102, 255),    # team 0 — orange-red
    1: (255, 102, 51),    # team 1 — blue
    -1: (0, 255, 255),    # referee — yellow
}
_UNKNOWN_BGR = (160, 160, 160)
_BALL_BGR = (0, 165, 255)
_MINIMAP_BG_BGR = (34, 90, 34)
_MINIMAP_LINE_BGR = (200, 200, 200)
_TEXT_BGR = (255, 255, 255)
_SHADOW_BGR = (0, 0, 0)


def _bgr_to_sv(bgr: tuple[int, int, int]) -> sv.Color:
    return sv.Color(r=bgr[2], g=bgr[1], b=bgr[0])


class FrameAnnotator:
    """Render visual overlays onto a single video frame.

    Every annotation layer can be toggled independently via ``Config``
    flags (``show_trails``, ``show_minimap``, etc.).

    Parameters:
        config: Pipeline configuration.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._team_colors: dict[int, tuple[int, int, int]] = dict(_TEAM_DEFAULTS_BGR)

        palette = sv.ColorPalette([
            _bgr_to_sv(_TEAM_DEFAULTS_BGR.get(-1, _UNKNOWN_BGR)),  # idx 0 → referee
            _bgr_to_sv(_TEAM_DEFAULTS_BGR.get(0, _UNKNOWN_BGR)),   # idx 1 → team 0
            _bgr_to_sv(_TEAM_DEFAULTS_BGR.get(1, _UNKNOWN_BGR)),   # idx 2 → team 1
            _bgr_to_sv(_UNKNOWN_BGR),                              # idx 3 → unknown
        ])

        self._box_ann = sv.BoxAnnotator(
            color=palette, thickness=2, color_lookup=sv.ColorLookup.CLASS,
        )
        self._id_label = sv.LabelAnnotator(
            color=palette, text_position=sv.Position.TOP_CENTER,
            text_padding=5, text_scale=0.45, text_thickness=1,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self._action_label = sv.LabelAnnotator(
            color=palette, text_position=sv.Position.BOTTOM_CENTER,
            text_padding=5, text_scale=0.35, text_thickness=1,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self._trace_ann = sv.TraceAnnotator(
            color=palette, trace_length=config.trail_length,
            thickness=2, color_lookup=sv.ColorLookup.CLASS,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_team_colors(self, colors: dict[int, tuple[int, int, int]]) -> None:
        """Override team colours (e.g. from :class:`TeamClassifier`).

        Args:
            colors: ``{team_id: (B, G, R)}``.
        """
        self._team_colors.update(colors)
        palette = sv.ColorPalette([
            _bgr_to_sv(self._team_colors.get(-1, _UNKNOWN_BGR)),
            _bgr_to_sv(self._team_colors.get(0, _UNKNOWN_BGR)),
            _bgr_to_sv(self._team_colors.get(1, _UNKNOWN_BGR)),
            _bgr_to_sv(_UNKNOWN_BGR),
        ])
        self._box_ann = sv.BoxAnnotator(
            color=palette, thickness=2, color_lookup=sv.ColorLookup.CLASS,
        )
        self._id_label = sv.LabelAnnotator(
            color=palette, text_position=sv.Position.TOP_CENTER,
            text_padding=5, text_scale=0.45, text_thickness=1,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self._action_label = sv.LabelAnnotator(
            color=palette, text_position=sv.Position.BOTTOM_CENTER,
            text_padding=5, text_scale=0.35, text_thickness=1,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self._trace_ann = sv.TraceAnnotator(
            color=palette, trace_length=self.config.trail_length,
            thickness=2, color_lookup=sv.ColorLookup.CLASS,
        )

    def annotate(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPlayer],
        team_labels: dict[int, int] | None = None,
        actions: dict[int, PlayerAction] | None = None,
        ball_track: TrackedPlayer | None = None,
        field_positions: dict[int, tuple[float, float]] | None = None,
        frame_number: int = 0,
    ) -> np.ndarray:
        """Draw all enabled annotation layers onto *frame* (modified in-place).

        Args:
            frame:           BGR image.
            tracks:          Active tracked players (excluding the ball).
            team_labels:     ``{track_id: team_id}``.
            actions:         ``{track_id: PlayerAction}``.
            ball_track:      Ball track, or ``None``.
            field_positions: ``{track_id: (yard_x, yard_y)}``.
            frame_number:    Current frame index.

        Returns:
            The annotated frame.
        """
        if team_labels is None:
            team_labels = {}
        if actions is None:
            actions = {}

        player_tracks = [
            t for t in tracks if t.track_id != BALL_TRACK_ID and t.is_active
        ]

        if player_tracks:
            dets = self._build_detections(player_tracks, team_labels)

            if self.config.show_trails:
                frame = self._trace_ann.annotate(scene=frame, detections=dets)

            frame = self._box_ann.annotate(scene=frame, detections=dets)

            id_labels = [f"#{t.track_id}" for t in player_tracks]
            frame = self._id_label.annotate(
                scene=frame, detections=dets, labels=id_labels,
            )

            if self.config.show_actions:
                act_labels = self._action_labels(player_tracks, actions)
                frame = self._action_label.annotate(
                    scene=frame, detections=dets, labels=act_labels,
                )

        if ball_track is not None and ball_track.is_active:
            self._draw_ball(frame, ball_track)

        if self.config.show_legend:
            self._draw_legend(frame, team_labels)

        self._draw_frame_info(frame, frame_number)

        if self.config.show_minimap and field_positions:
            self._draw_minimap(frame, field_positions, team_labels)

        return frame

    # ------------------------------------------------------------------
    # Supervision detection builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_detections(
        tracks: list[TrackedPlayer],
        team_labels: dict[int, int],
    ) -> sv.Detections:
        """Convert TrackedPlayer list → sv.Detections.

        ``class_id`` is mapped to palette index: referee(-1)→0,
        team0→1, team1→2, unknown→3.
        """
        xyxy = np.array([t.bbox for t in tracks], dtype=np.float32)
        conf = np.array([t.confidence for t in tracks], dtype=np.float32)
        cls = np.array(
            [team_labels.get(t.track_id, -2) + 1 for t in tracks], dtype=int,
        )
        cls = np.clip(cls, 0, 3)
        tid = np.array([t.track_id for t in tracks], dtype=int)
        return sv.Detections(
            xyxy=xyxy, confidence=conf, class_id=cls, tracker_id=tid,
        )

    # ------------------------------------------------------------------
    # Action label builder
    # ------------------------------------------------------------------

    def _action_labels(
        self,
        tracks: list[TrackedPlayer],
        actions: dict[int, PlayerAction],
    ) -> list[str]:
        labels: list[str] = []
        for t in tracks:
            pa = actions.get(t.track_id)
            if pa is None:
                labels.append("")
                continue
            parts = [pa.primary_action]
            if self.config.show_speed and pa.speed_mph is not None:
                parts.append(f"{pa.speed_mph:.0f} mph")
            labels.append(" · ".join(parts))
        return labels

    # ------------------------------------------------------------------
    # Ball marker
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_ball(frame: np.ndarray, ball: TrackedPlayer) -> None:
        cx, cy = int(ball.center[0]), int(ball.center[1])
        cv2.circle(frame, (cx, cy), 12, _BALL_BGR, 2)
        cv2.circle(frame, (cx, cy), 4, _BALL_BGR, -1)
        cv2.putText(
            frame, "BALL", (cx + 14, cy + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, _BALL_BGR, 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Legend (top-left)
    # ------------------------------------------------------------------

    def _draw_legend(
        self,
        frame: np.ndarray,
        team_labels: dict[int, int],
    ) -> None:
        counts: dict[int, int] = {}
        for tid in team_labels.values():
            counts[tid] = counts.get(tid, 0) + 1

        x0, y0 = 10, 10
        for team_id in sorted(counts):
            color = self._team_colors.get(team_id, _UNKNOWN_BGR)
            label = f"Ref" if team_id == -1 else f"Team {team_id}"
            text = f"{label}: {counts[team_id]}"
            cv2.rectangle(frame, (x0, y0), (x0 + 14, y0 + 14), color, -1)
            cv2.putText(
                frame, text, (x0 + 20, y0 + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, _TEXT_BGR, 1, cv2.LINE_AA,
            )
            y0 += 22

    # ------------------------------------------------------------------
    # Frame / timestamp info (top-right)
    # ------------------------------------------------------------------

    def _draw_frame_info(self, frame: np.ndarray, frame_number: int) -> None:
        fps = self.config.video_fps
        secs = frame_number / fps if fps > 0 else 0
        mins, secs = divmod(secs, 60)
        text = f"Frame {frame_number}  {int(mins):02d}:{secs:05.2f}"

        (tw, th), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1,
        )
        h, w = frame.shape[:2]
        x = w - tw - 12
        y = 22
        cv2.putText(
            frame, text, (x + 1, y + 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, _SHADOW_BGR, 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, _TEXT_BGR, 1, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Mini-map (bottom-right)
    # ------------------------------------------------------------------

    def _draw_minimap(
        self,
        frame: np.ndarray,
        field_positions: dict[int, tuple[float, float]],
        team_labels: dict[int, int],
    ) -> None:
        mw = self.config.minimap_width
        mh = self.config.minimap_height
        margin = 4

        minimap = np.full((mh, mw, 3), _MINIMAP_BG_BGR, dtype=np.uint8)

        fw = self.config.field_width_yards
        fh = self.config.field_height_yards

        # yard lines every 10 yards
        for yd in range(0, int(fw) + 1, 10):
            mx = int(yd / fw * (mw - 2 * margin)) + margin
            cv2.line(minimap, (mx, margin), (mx, mh - margin),
                     _MINIMAP_LINE_BGR, 1)
        cv2.rectangle(minimap, (margin, margin), (mw - margin, mh - margin),
                      _MINIMAP_LINE_BGR, 1)

        for tid, (yx, yy) in field_positions.items():
            mx = int(np.clip(yx / fw, 0, 1) * (mw - 2 * margin)) + margin
            my = int(np.clip(yy / fh, 0, 1) * (mh - 2 * margin)) + margin
            team_id = team_labels.get(tid, -2)
            if tid == BALL_TRACK_ID:
                color = _BALL_BGR
                cv2.circle(minimap, (mx, my), 3, color, -1)
            else:
                color = self._team_colors.get(team_id, _UNKNOWN_BGR)
                cv2.circle(minimap, (mx, my), 4, color, -1)

        h, w = frame.shape[:2]
        x1 = w - mw - 10
        y1 = h - mh - 10
        frame[y1:y1 + mh, x1:x1 + mw] = minimap
