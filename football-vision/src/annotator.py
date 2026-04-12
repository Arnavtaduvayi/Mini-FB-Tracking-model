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

from src.detection import Detection
from src.tracking import BALL_TRACK_ID, TrackedPlayer

if TYPE_CHECKING:
    from config import Config
    from src.action_classifier import PlayerAction

logger = logging.getLogger(__name__)

# ── Colour constants (BGR) ────────────────────────────────────────────

# Default BGR colours assigned to each role/team. These are used for bounding
# boxes, legend swatches, and mini-map dots unless overridden at runtime.
_TEAM_DEFAULTS_BGR: dict[int, tuple[int, int, int]] = {
    0: (51, 102, 255),    # team 0 — orange-red
    1: (255, 102, 51),    # team 1 — blue
    -1: (0, 255, 255),    # referee — yellow
    -2: (128, 128, 128),  # staff / coach — grey
}
_UNKNOWN_BGR = (160, 160, 160)       # fallback for unclassified players
_BALL_BGR = (0, 165, 255)            # orange circle for the ball
_MINIMAP_BG_BGR = (34, 90, 34)       # dark green field background
_MINIMAP_LINE_BGR = (200, 200, 200)  # yard-line colour on mini-map
_TEXT_BGR = (255, 255, 255)           # white text
_SHADOW_BGR = (0, 0, 0)              # black shadow behind text for readability


def _bgr_to_sv(bgr: tuple[int, int, int]) -> sv.Color:
    """Convert a BGR tuple (OpenCV convention) to a supervision Color (RGB)."""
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

        # Build a colour palette that supervision annotators index into.
        # The palette order must match _team_to_palette_idx() mapping.
        palette = sv.ColorPalette([
            _bgr_to_sv(_TEAM_DEFAULTS_BGR.get(-1, _UNKNOWN_BGR)),  # idx 0 → referee
            _bgr_to_sv(_TEAM_DEFAULTS_BGR.get(0, _UNKNOWN_BGR)),   # idx 1 → team 0
            _bgr_to_sv(_TEAM_DEFAULTS_BGR.get(1, _UNKNOWN_BGR)),   # idx 2 → team 1
            _bgr_to_sv(_UNKNOWN_BGR),                              # idx 3 → unknown
            _bgr_to_sv(_TEAM_DEFAULTS_BGR.get(-2, _UNKNOWN_BGR)),  # idx 4 → staff
        ])

        # Bounding box drawer — colours chosen by team/class assignment
        self._box_ann = sv.BoxAnnotator(
            color=palette, thickness=2, color_lookup=sv.ColorLookup.CLASS,
        )
        # Label above each box showing track ID (and role prefix for refs/staff)
        self._id_label = sv.LabelAnnotator(
            color=palette, text_position=sv.Position.TOP_CENTER,
            text_padding=5, text_scale=0.45, text_thickness=1,
            color_lookup=sv.ColorLookup.CLASS,
        )
        # Label below each box showing the classified action and speed
        self._action_label = sv.LabelAnnotator(
            color=palette, text_position=sv.Position.BOTTOM_CENTER,
            text_padding=5, text_scale=0.35, text_thickness=1,
            color_lookup=sv.ColorLookup.CLASS,
        )
        # Draws a fading trail behind each tracked player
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
        # Rebuild all annotators so they pick up the new colour palette
        palette = sv.ColorPalette([
            _bgr_to_sv(self._team_colors.get(-1, _UNKNOWN_BGR)),
            _bgr_to_sv(self._team_colors.get(0, _UNKNOWN_BGR)),
            _bgr_to_sv(self._team_colors.get(1, _UNKNOWN_BGR)),
            _bgr_to_sv(_UNKNOWN_BGR),
            _bgr_to_sv(self._team_colors.get(-2, _UNKNOWN_BGR)),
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

        # Separate players from the ball track; only annotate active tracks
        player_tracks = [
            t for t in tracks if t.track_id != BALL_TRACK_ID and t.is_active
        ]

        if player_tracks:
            # Convert our TrackedPlayer list into a supervision Detections object
            dets = self._build_detections(player_tracks, team_labels)

            # Layer 1: movement trails (drawn first so boxes sit on top)
            if self.config.show_trails:
                frame = self._trace_ann.annotate(scene=frame, detections=dets)

            # Layer 2: bounding boxes around each player
            frame = self._box_ann.annotate(scene=frame, detections=dets)

            # Layer 3: ID labels above each box (prefixed with role for non-players)
            id_labels = []
            for t in player_tracks:
                tid = team_labels.get(t.track_id, -1)
                if tid == -1:
                    id_labels.append(f"REF #{t.track_id}")
                elif tid == -2:
                    id_labels.append(f"STAFF #{t.track_id}")
                else:
                    id_labels.append(f"#{t.track_id}")
            frame = self._id_label.annotate(
                scene=frame, detections=dets, labels=id_labels,
            )

            # Layer 4: action/speed labels below each box (optional)
            if self.config.show_actions:
                act_labels = self._action_labels(player_tracks, actions)
                frame = self._action_label.annotate(
                    scene=frame, detections=dets, labels=act_labels,
                )

        # Draw the ball as a distinctive circle+label so it's easy to spot
        if ball_track is not None and ball_track.is_active:
            self._draw_ball(frame, ball_track)

        # Top-left legend showing team colours and player counts
        if self.config.show_legend:
            self._draw_legend(frame, team_labels)

        # Top-right frame counter and timestamp
        self._draw_frame_info(frame, frame_number)

        # Bottom-right overhead mini-map with player dot positions
        if self.config.show_minimap and field_positions:
            self._draw_minimap(frame, field_positions, team_labels)

        return frame

    def draw_play_state(
        self,
        frame: np.ndarray,
        state_label: str,
    ) -> None:
        """Draw the current play state as a badge in the top-centre.

        Args:
            frame:       BGR image (modified in-place).
            state_label: Text like ``"PRE_SNAP"`` or ``"LIVE_PLAY"``.
        """
        # Each play state gets a distinct background colour for quick visual cues
        color_map: dict[str, tuple[int, int, int]] = {
            "PRE_SNAP": (0, 200, 200),       # cyan — formation setup
            "LIVE_PLAY": (0, 200, 0),         # green — action in progress
            "PLAY_OVER": (0, 0, 200),         # red — play ended
            "BETWEEN_PLAYS": (160, 160, 160), # grey — downtime
        }
        bg = color_map.get(state_label, (160, 160, 160))

        # Measure text size to centre the badge horizontally on the frame
        (tw, th), _ = cv2.getTextSize(
            state_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2,
        )
        h, w = frame.shape[:2]
        cx = w // 2
        pad = 8
        x1 = cx - tw // 2 - pad
        y1 = 6
        x2 = cx + tw // 2 + pad
        y2 = y1 + th + pad * 2

        # Semi-transparent filled rectangle as badge background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bg, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        # Solid border on top of the blended background
        cv2.rectangle(frame, (x1, y1), (x2, y2), bg, 2)
        cv2.putText(
            frame, state_label,
            (cx - tw // 2, y1 + th + pad),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, _TEXT_BGR, 2, cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Supervision detection builder
    # ------------------------------------------------------------------

    @staticmethod
    def _team_to_palette_idx(team_id: int) -> int:
        """Map team_id to palette index: -1→0, 0→1, 1→2, unknown→3, -2→4."""
        if team_id == -1:
            return 0
        if team_id == -2:
            return 4
        if 0 <= team_id <= 1:
            return team_id + 1
        return 3

    @staticmethod
    def _build_detections(
        tracks: list[TrackedPlayer],
        team_labels: dict[int, int],
    ) -> sv.Detections:
        """Convert TrackedPlayer list to sv.Detections."""
        xyxy = np.array([t.bbox for t in tracks], dtype=np.float32)
        conf = np.array([t.confidence for t in tracks], dtype=np.float32)
        cls = np.array(
            [FrameAnnotator._team_to_palette_idx(
                team_labels.get(t.track_id, -1),
            ) for t in tracks],
            dtype=int,
        )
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
            # Combine action name with optional speed, e.g. "Sprint · 14 mph"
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
        """Draw a target-style marker (outer ring + filled dot) at the ball position."""
        cx, cy = int(ball.center[0]), int(ball.center[1])
        cv2.circle(frame, (cx, cy), 12, _BALL_BGR, 2)   # outer ring
        cv2.circle(frame, (cx, cy), 4, _BALL_BGR, -1)    # filled centre dot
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
        """Draw a colour-coded legend with player counts for each team/role."""
        # Tally how many players belong to each team/role
        counts: dict[int, int] = {}
        for tid in team_labels.values():
            counts[tid] = counts.get(tid, 0) + 1

        x0, y0 = 10, 10  # starting position for the legend stack
        for team_id in sorted(counts):
            color = self._team_colors.get(team_id, _UNKNOWN_BGR)
            if team_id == -1:
                label = "Ref"
            elif team_id == -2:
                label = "Staff"
            else:
                label = f"Team {team_id}"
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
        """Show frame number and MM:SS.ss timestamp in the top-right corner."""
        fps = self.config.video_fps
        secs = frame_number / fps if fps > 0 else 0
        mins, secs = divmod(secs, 60)
        text = f"Frame {frame_number}  {int(mins):02d}:{secs:05.2f}"

        # Position the text right-aligned with a small margin
        (tw, th), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1,
        )
        h, w = frame.shape[:2]
        x = w - tw - 12
        y = 22
        # Draw black shadow first, then white text on top for contrast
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

        # Create a blank green rectangle representing the football field
        minimap = np.full((mh, mw, 3), _MINIMAP_BG_BGR, dtype=np.uint8)

        fw = self.config.field_width_yards
        fh = self.config.field_height_yards

        # Draw vertical yard lines every 10 yards and a border rectangle
        for yd in range(0, int(fw) + 1, 10):
            mx = int(yd / fw * (mw - 2 * margin)) + margin
            cv2.line(minimap, (mx, margin), (mx, mh - margin),
                     _MINIMAP_LINE_BGR, 1)
        cv2.rectangle(minimap, (margin, margin), (mw - margin, mh - margin),
                      _MINIMAP_LINE_BGR, 1)

        # Plot each tracked entity as a coloured dot on the mini-map
        for tid, (yx, yy) in field_positions.items():
            # Normalise yard coordinates to mini-map pixel coordinates
            mx = int(np.clip(yx / fw, 0, 1) * (mw - 2 * margin)) + margin
            my = int(np.clip(yy / fh, 0, 1) * (mh - 2 * margin)) + margin
            team_id = team_labels.get(tid, -2)
            if tid == BALL_TRACK_ID:
                color = _BALL_BGR
                cv2.circle(minimap, (mx, my), 3, color, -1)
            else:
                color = self._team_colors.get(team_id, _UNKNOWN_BGR)
                cv2.circle(minimap, (mx, my), 4, color, -1)

        # Paste the mini-map onto the bottom-right corner of the main frame
        h, w = frame.shape[:2]
        x1 = w - mw - 10
        y1 = h - mh - 10
        frame[y1:y1 + mh, x1:x1 + mw] = minimap

    # ------------------------------------------------------------------
    # Debug: draw rejected / filtered detections
    # ------------------------------------------------------------------

    @staticmethod
    def draw_rejected(
        frame: np.ndarray,
        rejected: list[Detection],
        sideline_ids: set[int] | None = None,
        tracks: list[TrackedPlayer] | None = None,
    ) -> np.ndarray:
        """Draw rejected detections as grey semi-transparent boxes.

        Also draws sideline-flagged tracks in a distinct style.

        Args:
            frame:        BGR image (modified in-place).
            rejected:     Detections rejected by :class:`PlayerFilter`.
            sideline_ids: Track IDs flagged as sideline by the motion filter.
            tracks:       Active tracked players (for drawing sideline overlays).

        Returns:
            The annotated frame.
        """
        # First pass: draw filled grey rectangles on a copy for blending
        overlay = frame.copy()

        for det in rejected:
            x1, y1, x2, y2 = (
                int(det.bbox[0]), int(det.bbox[1]),
                int(det.bbox[2]), int(det.bbox[3]),
            )
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (128, 128, 128), -1)

        # Blend at 35% opacity so the underlying frame is still visible
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

        # Second pass: draw thin grey border and red "X" marker on each rejection
        for det in rejected:
            x1, y1, x2, y2 = (
                int(det.bbox[0]), int(det.bbox[1]),
                int(det.bbox[2]), int(det.bbox[3]),
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
            cv2.putText(frame, "X", (x1 + 2, y1 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1,
                        cv2.LINE_AA)

        # Highlight tracks flagged as sideline personnel with a teal border
        if sideline_ids and tracks:
            for tp in tracks:
                if tp.track_id in sideline_ids:
                    x1, y1, x2, y2 = (
                        int(tp.bbox[0]), int(tp.bbox[1]),
                        int(tp.bbox[2]), int(tp.bbox[3]),
                    )
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 128, 128), 2)
                    cv2.putText(frame, "SIDELINE", (x1, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (0, 128, 128), 1, cv2.LINE_AA)

        return frame
