"""Read and write video frames with OpenCV.

Both :class:`VideoReader` and :class:`VideoWriter` support the context-
manager protocol (``with`` statement) so resources are released
automatically.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Generator

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_IS_MAC = sys.platform == "darwin"

_CODEC_MAP: dict[str, str] = {
    ".mp4": "avc1" if _IS_MAC else "mp4v",
    ".avi": "XVID",
    ".mov": "avc1" if _IS_MAC else "mp4v",
    ".mkv": "X264",
    ".wmv": "WMV2",
}


class VideoReader:
    """Iterate over frames of a video file.

    Parameters:
        path: Filesystem path to the input video.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._cap: cv2.VideoCapture | None = None
        self._fps: float = 0.0
        self._width: int = 0
        self._height: int = 0
        self._total: int = 0
        self.open()

    # -- lifecycle -----------------------------------------------------

    def open(self) -> None:
        """Open (or re-open) the underlying ``VideoCapture``."""
        if self._cap is not None:
            self._cap.release()

        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise IOError(f"Cannot open video: {self.path}")

        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            "Opened %s — %dx%d @ %.1f fps, %d frames.",
            self.path, self._width, self._height, self._fps, self._total,
        )

    def release(self) -> None:
        """Release the ``VideoCapture`` resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    # -- frame iteration -----------------------------------------------

    def frames(self) -> Generator[np.ndarray, None, None]:
        """Yield BGR frames one at a time.

        Yields:
            ``(H, W, 3)`` BGR NumPy arrays.
        """
        if self._cap is None:
            self.open()
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            yield frame

    # -- metadata properties -------------------------------------------

    @property
    def fps(self) -> float:
        """Frames per second of the source video."""
        return self._fps

    @property
    def resolution(self) -> tuple[int, int]:
        """``(width, height)`` of the source video in pixels."""
        return (self._width, self._height)

    @property
    def frame_count(self) -> int:
        """Total number of frames in the video."""
        return self._total


class VideoWriter:
    """Write annotated frames to a video file.

    The codec is selected automatically from the file extension.

    Parameters:
        path:       Output file path.
        fps:        Frames per second.
        resolution: ``(width, height)`` in pixels.
    """

    def __init__(self, path: str, fps: float, resolution: tuple[int, int]) -> None:
        self.path = path
        self._fps = fps
        self.resolution = resolution
        self._writer: cv2.VideoWriter | None = None
        self.frames_written: int = 0

    # -- lifecycle -----------------------------------------------------

    def open(self) -> None:
        """Open the ``VideoWriter`` with a codec derived from the file extension."""
        ext = Path(self.path).suffix.lower()
        fourcc_str = _CODEC_MAP.get(ext, "mp4v")
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)

        Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        self._writer = cv2.VideoWriter(
            self.path, fourcc, self._fps, self.resolution,
        )
        if not self._writer.isOpened():
            raise IOError(f"Cannot open output video: {self.path}")

        logger.info(
            "Opened writer %s — %dx%d @ %.1f fps (%s).",
            self.path, *self.resolution, self._fps, fourcc_str,
        )

    def release(self) -> None:
        """Flush and close the video file."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.info("Writer closed — %d frames written to %s.",
                        self.frames_written, self.path)

    def __enter__(self) -> VideoWriter:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    # -- writing -------------------------------------------------------

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame.

        The writer is opened lazily on the first call if it hasn't been
        opened via :meth:`open` or the context manager.

        Args:
            frame: ``(H, W, 3)`` BGR image.
        """
        if self._writer is None:
            self.open()
        self._writer.write(frame)
        self.frames_written += 1
