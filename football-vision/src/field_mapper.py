"""Homography-based mapping from pixel coordinates to field coordinates.

Computes a perspective transform that maps the camera view onto a
top-down 2-D field model (in yards).  This allows downstream analytics
such as formation detection and distance-covered estimation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from config import Config


class FieldMapper:
    """Map pixel locations to real-world field coordinates.

    Parameters:
        config: Pipeline configuration — ``field_width_yards`` and
                ``field_height_yards`` are read from here.
    """

    def __init__(self, config: Config) -> None:
        """Initialise with field dimensions; homography is computed later.

        Args:
            config: Pipeline configuration object.
        """
        self.config = config
        self._homography: np.ndarray | None = None

    def compute_homography(
        self,
        src_points: np.ndarray,
        dst_points: np.ndarray,
    ) -> None:
        """Compute the 3×3 homography from matched point correspondences.

        Args:
            src_points: ``(N, 2)`` pixel coordinates of field landmarks
                        visible in the frame.
            dst_points: ``(N, 2)`` corresponding real-world yard
                        coordinates on the canonical field model.
        """
        raise NotImplementedError

    def pixel_to_field(self, points: np.ndarray) -> np.ndarray:
        """Project pixel coordinates onto the field plane.

        Args:
            points: ``(N, 2)`` pixel coordinates.

        Returns:
            ``(N, 2)`` field coordinates in yards.

        Raises:
            RuntimeError: If :meth:`compute_homography` has not been
                called yet.
        """
        raise NotImplementedError

    def field_to_pixel(self, points: np.ndarray) -> np.ndarray:
        """Back-project field coordinates into the pixel domain.

        Args:
            points: ``(N, 2)`` field coordinates in yards.

        Returns:
            ``(N, 2)`` corresponding pixel coordinates.

        Raises:
            RuntimeError: If the homography has not been computed.
        """
        raise NotImplementedError
