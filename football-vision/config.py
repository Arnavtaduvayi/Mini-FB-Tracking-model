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

    # ── Action classifier speed thresholds (pixels / frame) ──────────
    # NOTE: these need tuning per camera angle, zoom level, and
    # resolution.  Run ``ActionClassifier.calibrate()`` on a short clip
    # to obtain sensible starting values for your footage.
    speed_stationary: float = 1.0
    speed_walking_max: float = 4.0
    speed_jogging_max: float = 10.0
    near_ball_distance_px: float = 150.0
    cutting_angle_deg: float = 60.0
    cutting_min_speed: float = 5.0
    backpedal_angle_deg: float = 150.0

    # ── Pose estimation (TIER 2, optional) ───────────────────────────
    use_pose_estimation: bool = False
    pose_model_path: str = "yolov8x-pose.pt"

    # ── Video metadata ───────────────────────────────────────────────
    video_fps: float = 30.0

    # ── Field mapping / calibration ──────────────────────────────────
    calibration_path: str = "calibration.json"

    # ── Annotation toggles ───────────────────────────────────────────
    show_trails: bool = True
    show_minimap: bool = True
    show_speed: bool = True
    show_actions: bool = True
    show_legend: bool = True
    trail_length: int = 30
    minimap_width: int = 200
    minimap_height: int = 120

    # ── Performance ──────────────────────────────────────────────────
    detect_every_n: int = 1
    use_fp16: bool = False

    # ── ROI masking (fraction of frame height to ignore) ─────────────
    roi_mask_top: float = 0.0
    roi_mask_bottom: float = 0.0

    # ── Replay detection ─────────────────────────────────────────────
    replay_detection: bool = True
    replay_similarity_threshold: float = 0.97
    replay_buffer_seconds: float = 5.0

    # ── Zoom change detection ────────────────────────────────────────
    zoom_change_ratio: float = 0.35
    zoom_change_min_tracks: int = 5

    # ── Data export ──────────────────────────────────────────────────
    output_format: str | None = None
