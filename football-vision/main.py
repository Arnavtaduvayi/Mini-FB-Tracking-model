#!/usr/bin/env python3
"""CLI entry point for the football-vision pipeline.

Parses command-line arguments, builds a :class:`config.Config`, and
orchestrates the full detect → track → classify → annotate → write loop.

Usage::

    python main.py --input match.mp4 --output output/annotated.mp4 --confidence 0.4
"""

from __future__ import annotations

import argparse
import sys

from config import Config
from src.detection import PlayerDetector
from src.tracking import MultiObjectTracker
from src.team_classifier import TeamClassifier
from src.action_classifier import ActionClassifier
from src.field_mapper import FieldMapper
from src.annotator import FrameAnnotator
from src.video_io import VideoReader, VideoWriter
from src.utils import ensure_directory


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build the argument parser and return parsed arguments.

    Args:
        argv: Raw argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="football-vision: detect, track, and analyse players in broadcast football footage.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to the input video file (overrides Config.input_video_path).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path for the annotated output video (overrides Config.output_video_path).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="YOLOv8 model checkpoint name or path (overrides Config.yolo_model).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Minimum detection confidence threshold (overrides Config.confidence_threshold).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda", "mps"],
        help="Compute device (overrides Config.device).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    """Merge CLI overrides into a :class:`Config` instance.

    Args:
        args: Parsed CLI arguments.

    Returns:
        A fully-resolved :class:`Config`.
    """
    overrides: dict[str, object] = {}
    if args.input is not None:
        overrides["input_video_path"] = args.input
    if args.output is not None:
        overrides["output_video_path"] = args.output
    if args.model is not None:
        overrides["yolo_model"] = args.model
    if args.confidence is not None:
        overrides["confidence_threshold"] = args.confidence
    if args.device is not None:
        overrides["device"] = args.device
    return Config(**overrides)


def run_pipeline(config: Config) -> None:
    """Execute the full video-processing pipeline.

    Steps:
        1. Open the input video and prepare the output writer.
        2. Load the YOLO detector and initialise the tracker.
        3. For each frame: detect → track → classify team → classify action.
        4. Annotate the frame and write it to disk.

    Args:
        config: Fully-resolved pipeline configuration.
    """
    raise NotImplementedError("Pipeline logic not yet implemented.")


def main() -> None:
    """Parse CLI arguments and launch the pipeline."""
    args = parse_args()
    config = build_config(args)

    import os
    ensure_directory(os.path.dirname(config.output_video_path))

    print(f"[football-vision] device : {config.device}")
    print(f"[football-vision] input  : {config.input_video_path}")
    print(f"[football-vision] output : {config.output_video_path}")
    print(f"[football-vision] model  : {config.yolo_model}")

    run_pipeline(config)


if __name__ == "__main__":
    main()
