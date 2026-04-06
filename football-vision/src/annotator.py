"""Draw bounding boxes, labels, trails, and a mini-map on video frames.

Uses the *supervision* library for high-quality, configurable
annotations on top of raw OpenCV frames.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from config import Config


class FrameAnnotator:
    """Render visual overlays onto a single video frame.

    Parameters:
        config: Pipeline configuration (used for colour palettes, etc.).
    """

    def __init__(self, config: Config) -> None:
        """Pre-build supervision annotator objects.

        Args:
            config: Pipeline configuration object.
        """
        self.config = config

    def draw_boxes(
        self,
        frame: np.ndarray,
        tracks: np.ndarray,
        team_labels: list[int] | None = None,
    ) -> np.ndarray:
        """Draw coloured bounding boxes for every tracked player.

        Args:
            frame:       BGR image to annotate (modified in-place and returned).
            tracks:      ``(M, 7)`` tracked-object array.
            team_labels: Optional per-track team ID used to pick box colour.

        Returns:
            The annotated frame.
        """
        raise NotImplementedError

    def draw_labels(
        self,
        frame: np.ndarray,
        tracks: np.ndarray,
        labels: list[str],
    ) -> np.ndarray:
        """Overlay text labels (e.g. action or player ID) above each box.

        Args:
            frame:  BGR image.
            tracks: ``(M, 7)`` tracked-object array.
            labels: One label string per track.

        Returns:
            The annotated frame.
        """
        raise NotImplementedError

    def draw_trails(
        self,
        frame: np.ndarray,
        track_history: dict[int, list[tuple[int, int]]],
    ) -> np.ndarray:
        """Draw motion trails (polylines) for each active track.

        Args:
            frame:         BGR image.
            track_history: Mapping from track ID to a list of past
                           centre-point ``(x, y)`` positions.

        Returns:
            The annotated frame.
        """
        raise NotImplementedError

    def draw_minimap(
        self,
        frame: np.ndarray,
        field_positions: dict[int, tuple[float, float]],
        team_labels: dict[int, int] | None = None,
    ) -> np.ndarray:
        """Composite a top-down mini-map in the corner of the frame.

        Args:
            frame:           BGR image.
            field_positions: Track ID → ``(x_yards, y_yards)`` on the
                             canonical field model.
            team_labels:     Optional track ID → team label for colouring.

        Returns:
            The annotated frame with mini-map overlay.
        """
        raise NotImplementedError
