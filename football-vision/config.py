"""Centralised configuration for the football-vision pipeline.

All tunable parameters live here so they can be overridden from the CLI
or a YAML/JSON file without touching source code.
"""

from __future__ import annotations

import sys

import torch
from dataclasses import dataclass, field


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Config:
    """Runtime configuration for every stage of the pipeline."""

    input_video_path: str = "sample.mp4"
    output_video_path: str = "output/annotated.mp4"
    yolo_model: str = "yolov8x.pt"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5
    device: str = field(default_factory=_default_device)
    fast_mode: bool = False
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

    # ── Auto-calibration ─────────────────────────────────────────────
    calibration_frames: int = 150
    pixels_per_yard_hint: float | None = None

    # ── Pose estimation (TIER 2, optional) ───────────────────────────
    use_pose_estimation: bool = False
    pose_model_path: str = "yolov8x-pose.pt"

    # ── Play state ───────────────────────────────────────────────────
    show_play_state: bool = True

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
    replay_detection: bool = False
    replay_similarity_threshold: float = 0.97
    replay_buffer_seconds: float = 5.0
    replay_skip_recent_seconds: float = 1.0

    # ── Zoom change detection ────────────────────────────────────────
    zoom_change_ratio: float = 0.35
    zoom_change_min_tracks: int = 5

    # ── Advanced tracking ─────────────────────────────────────────────
    lost_track_buffer: int = 60
    appearance_weight: float = 0.3
    use_camera_compensation: bool = True
    merge_distance_px: float = 20.0
    merge_duration_frames: int = 10

    # ── Player filtering ─────────────────────────────────────────────
    use_roi_filter: bool = True
    use_size_filter: bool = True
    use_ground_color_filter: bool = True
    use_motion_filter: bool = True
    roi_path: str = "roi.json"
    min_bbox_area_ratio: float = 0.3
    max_bbox_area_ratio: float = 3.0
    stationary_threshold: float = 0.5
    stationary_timeout_frames: int = 90
    grass_h_low: int = 30
    grass_h_high: int = 85
    grass_s_low: int = 40
    grass_s_high: int = 255
    grass_v_low: int = 30
    grass_v_high: int = 255

    # ── Team classifier ──────────────────────────────────────────────
    team_lock_frames: int = 15
    team_override_frames: int = 10
    show_staff: bool = False

    # ── Debug ────────────────────────────────────────────────────────
    debug_filters: bool = False

    # ── Data export ──────────────────────────────────────────────────
    output_format: str | None = None
