"""Read and write video frames with OpenCV.

Provides thin wrappers around :class:`cv2.VideoCapture` and
:class:`cv2.VideoWriter` so the rest of the codebase never interacts
with OpenCV's C-style API directly.
"""

from __future__ import annotations

from typing import Generator

import numpy as np


class VideoReader:
    """Iterate over frames of a video file.

    Parameters:
        path: Filesystem path to the input video.
    """

    def __init__(self, path: str) -> None:
        """Open the video file and read metadata (fps, resolution).

        Args:
            path: Path to a video file readable by OpenCV.
        """
        self.path = path
        self._cap = None  # cv2.VideoCapture handle

    def open(self) -> None:
        """Open (or re-open) the underlying VideoCapture."""
        raise NotImplementedError

    def frames(self) -> Generator[np.ndarray, None, None]:
        """Yield BGR frames one at a time.

        Yields:
            ``(H, W, 3)`` BGR NumPy arrays.
        """
        raise NotImplementedError

    @property
    def fps(self) -> float:
        """Frames per second of the source video."""
        raise NotImplementedError

    @property
    def resolution(self) -> tuple[int, int]:
        """``(width, height)`` of the source video in pixels."""
        raise NotImplementedError

    @property
    def frame_count(self) -> int:
        """Total number of frames in the video."""
        raise NotImplementedError

    def release(self) -> None:
        """Release the VideoCapture resource."""
        raise NotImplementedError


class VideoWriter:
    """Write annotated frames to a video file.

    Parameters:
        path:       Output file path.
        fps:        Frames per second.
        resolution: ``(width, height)`` in pixels.
    """

    def __init__(self, path: str, fps: float, resolution: tuple[int, int]) -> None:
        """Create (but do not yet open) the underlying VideoWriter.

        Args:
            path:       Destination file path.
            fps:        Target frame rate.
            resolution: ``(width, height)`` of every frame.
        """
        self.path = path
        self.fps = fps
        self.resolution = resolution
        self._writer = None  # cv2.VideoWriter handle

    def open(self) -> None:
        """Open the VideoWriter with an MP4V codec."""
        raise NotImplementedError

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame.

        Args:
            frame: ``(H, W, 3)`` BGR image.
        """
        raise NotImplementedError

    def release(self) -> None:
        """Flush and close the video file."""
        raise NotImplementedError
