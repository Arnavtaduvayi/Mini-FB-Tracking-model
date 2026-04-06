"""Centralised configuration for the football-vision pipeline.

All tunable parameters live here so they can be overridden from the CLI
or a YAML/JSON file without touching source code.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field


@dataclass
class Config:
    """Runtime configuration for every stage of the pipeline.

    Attributes:
        input_video_path:      Path to the raw match footage.
        output_video_path:     Where the annotated video will be written.
        yolo_model:            YOLO checkpoint name or path (downloaded on first run).
        confidence_threshold:  Minimum detection confidence to keep a box.
        iou_threshold:         IoU threshold for non-max suppression.
        device:                Compute device — ``"cuda"`` when a GPU is available,
                               otherwise ``"cpu"``.
        tracker_type:          Multi-object tracker backend (``"bytetrack"`` or
                               ``"botsort"``).
        num_teams:             Number of teams to separate via jersey-colour clustering.
        field_width_yards:     Regulation field width used for the homography mapping.
        field_height_yards:    Regulation field height used for the homography mapping.
        max_track_age:         Frames a track can survive without a matching detection
                               before it is dropped.
        action_window_frames:  Size of the rolling temporal window fed to the action
                               classifier.
    """

    input_video_path: str = "sample.mp4"
    output_video_path: str = "output/annotated.mp4"
    yolo_model: str = "yolov8x.pt"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    tracker_type: str = "bytetrack"
    num_teams: int = 2
    field_width_yards: float = 100.0
    field_height_yards: float = 53.3
    max_track_age: int = 30
    action_window_frames: int = 15
