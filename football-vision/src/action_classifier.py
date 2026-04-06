"""Classify what each tracked player is doing.

Uses a rolling temporal window of bounding-box positions and
(optionally) pose key-points to label player actions such as
*running*, *standing*, *sprinting*, *tackling*, etc.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from config import Config


class ActionClassifier:
    """Per-player action classification over a sliding window.

    Parameters:
        config: Pipeline configuration — ``action_window_frames`` is
                read from here.
    """

    ACTIONS: list[str] = [
        "standing",
        "walking",
        "jogging",
        "sprinting",
        "tackling",
        "unknown",
    ]

    def __init__(self, config: Config) -> None:
        """Set up internal buffers and (optional) model weights.

        Args:
            config: Pipeline configuration object.
        """
        self.config = config
        self._history: dict[int, list[np.ndarray]] = {}

    def update(self, track_id: int, bbox: np.ndarray) -> None:
        """Append the latest bounding box for a track to its history buffer.

        Args:
            track_id: Unique tracker ID.
            bbox:     ``[x1, y1, x2, y2]`` bounding box.
        """
        raise NotImplementedError

    def classify(self, track_id: int) -> str:
        """Return the current action label for the given track.

        Classification is based on the displacement, velocity, and
        aspect-ratio changes observed over the last
        ``config.action_window_frames`` frames.

        Args:
            track_id: Unique tracker ID.

        Returns:
            One of :pyattr:`ACTIONS`.
        """
        raise NotImplementedError

    def clear_track(self, track_id: int) -> None:
        """Remove history for a dropped track.

        Args:
            track_id: Unique tracker ID to purge.
        """
        raise NotImplementedError
