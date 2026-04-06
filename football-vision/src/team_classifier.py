"""Jersey-colour clustering to assign players to teams.

Crops each tracked player, extracts a dominant-colour descriptor from
the jersey region, and uses K-Means (k = ``config.num_teams``) to
split players into team clusters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from config import Config


class TeamClassifier:
    """Cluster tracked players into teams by jersey colour.

    Parameters:
        config: Pipeline configuration — ``num_teams`` is read from here.
    """

    def __init__(self, config: Config) -> None:
        """Initialise the classifier and colour-extraction pipeline.

        Args:
            config: Pipeline configuration object.
        """
        self.config = config
        self._kmeans = None  # Fitted KMeans model

    def extract_jersey_colour(
        self, frame: np.ndarray, bbox: np.ndarray
    ) -> np.ndarray:
        """Extract a representative colour vector from the jersey region.

        The jersey area is approximated as the upper-centre portion of
        the bounding box.  Pixels are converted to HSV and a histogram
        or mean colour is computed.

        Args:
            frame: Full BGR frame.
            bbox:  ``[x1, y1, x2, y2]`` bounding box for one player.

        Returns:
            A 1-D colour feature vector (e.g. mean HSV or histogram).
        """
        raise NotImplementedError

    def fit(self, colour_features: np.ndarray) -> None:
        """Fit the K-Means model on a batch of colour features.

        Should be called once enough players have been observed
        (typically after the first few seconds of video).

        Args:
            colour_features: ``(N, D)`` array of colour descriptors.
        """
        raise NotImplementedError

    def predict(self, colour_feature: np.ndarray) -> int:
        """Assign a single player to a team cluster.

        Args:
            colour_feature: 1-D colour descriptor for one player.

        Returns:
            Team label (integer in ``[0, num_teams)``).
        """
        raise NotImplementedError
