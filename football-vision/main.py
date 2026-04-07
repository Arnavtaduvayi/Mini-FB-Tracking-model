#!/usr/bin/env python3
"""CLI entry point for the football-vision pipeline.

Parses command-line arguments, builds a :class:`config.Config`, and
orchestrates the full detect -> track -> classify -> annotate -> write loop.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import platform
import signal
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import Config
from src.action_classifier import ActionClassifier, PlayerAction
from src.annotator import FrameAnnotator
from src.detection import Detection, PlayerDetector
from src.field_mapper import FieldMapper
from src.play_state import PlayByPlayLogger, PlayState, PlayStateMachine
from src.player_filter import PlayerFilter
from src.report import generate_html_report
from src.team_classifier import TeamClassifier
from src.tracking import BALL_TRACK_ID, PlayerTracker, TrackedPlayer
from src.utils import ensure_directory
from src.video_io import VideoReader, VideoWriter

logger = logging.getLogger("football-vision")

_IS_MAC = sys.platform == "darwin"

# ── Graceful shutdown flag ────────────────────────────────────────────

_interrupted = False


def _on_sigint(sig: int, frame: Any) -> None:  # noqa: ARG001
    global _interrupted  # noqa: PLW0603
    _interrupted = True
    logger.warning("Ctrl+C received — finishing current frame then saving.")


# ── Preview helper (Mac-safe) ─────────────────────────────────────────

class _PreviewWindow:
    """Cross-platform preview window with matplotlib fallback for macOS."""

    def __init__(self) -> None:
        self._use_mpl = False
        self._fig = None
        self._ax = None
        self._im = None
        if _IS_MAC:
            self._use_mpl = True

    def show(self, frame: np.ndarray) -> bool:
        """Display *frame*. Returns True if user pressed 'q' to quit."""
        if self._use_mpl:
            return self._show_mpl(frame)
        return self._show_cv2(frame)

    def _show_cv2(self, frame: np.ndarray) -> bool:
        cv2.imshow("football-vision", frame)
        return (cv2.waitKey(1) & 0xFF) == ord("q")

    def _show_mpl(self, frame: np.ndarray) -> bool:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._fig is None:
            plt.ion()
            self._fig, self._ax = plt.subplots(1, 1, figsize=(12, 7))
            self._im = self._ax.imshow(rgb)
            self._ax.axis("off")
            self._fig.tight_layout(pad=0)
            self._fig.canvas.mpl_connect("key_press_event", self._on_key)
            self._quit_requested = False
        else:
            self._im.set_data(rgb)
        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()
        plt.pause(0.001)
        return self._quit_requested

    def _on_key(self, event: Any) -> None:
        if event.key == "q":
            self._quit_requested = True

    def close(self) -> None:
        if self._use_mpl:
            import matplotlib.pyplot as plt
            plt.close("all")
        else:
            cv2.destroyAllWindows()


# ── CLI ───────────────────────────────────────────────────────────────

_EPILOG = """
examples:
  # Basic analysis
  python main.py --input game.mp4

  # Fast mode on MacBook (~3x faster, slightly less accurate)
  python main.py --input game.mp4 --fast

  # Preview live, process frames 200–800
  python main.py --input game.mp4 --preview --frame-range 200 800

  # Export per-player CSV data + half-precision GPU inference
  python main.py --input game.mp4 --half --output-format csv

  # Calibrate field mapping interactively
  python main.py --input game.mp4 --calibrate

  # Define playing-field ROI to filter sideline detections
  python main.py --input game.mp4 --set-roi

  # Full debug run
  python main.py --input game.mp4 --debug-filters --show-staff --log-level DEBUG
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build the argument parser and return parsed arguments."""
    p = argparse.ArgumentParser(
        prog="football-vision",
        description=(
            "Detect, track, and analyse players in broadcast football "
            "footage.  Produces an annotated video, a JSON game report, "
            "a play-by-play log, and an HTML summary dashboard."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    g_io = p.add_argument_group("input / output")
    g_io.add_argument("--input", type=str, default=None,
                      help="Path to input video (default: sample.mp4).")
    g_io.add_argument("--output", type=str, default=None,
                      help="Path for annotated output video "
                           "(default: output/annotated.mp4).")
    g_io.add_argument("--output-format", type=str, default=None,
                      choices=["csv", "json"],
                      help="Also export per-frame per-player data "
                           "as CSV or JSON-lines alongside the video.")

    g_model = p.add_argument_group("model & device")
    g_model.add_argument("--model", type=str, default=None,
                         help="YOLOv8 checkpoint name or path "
                              "(default: yolov8x.pt).")
    g_model.add_argument("--confidence", type=float, default=None,
                         help="Minimum detection confidence (default: 0.35).")
    g_model.add_argument("--device", type=str, default=None,
                         choices=["cpu", "cuda", "mps"],
                         help="Compute device.  Auto-detected if omitted "
                              "(CUDA > MPS > CPU).")
    g_model.add_argument("--half", action="store_true",
                         help="Use FP16 half-precision on GPU.")

    g_perf = p.add_argument_group("performance")
    g_perf.add_argument("--fast", action="store_true",
                        help="Fast mode: yolov8m model, every-3rd-frame "
                             "detection, no pose estimation.  ~3x faster.")
    g_perf.add_argument("--detect-every-n", type=int, default=None,
                        metavar="N",
                        help="Run detection every Nth frame and "
                             "interpolate skipped frames (default: 1).")

    g_view = p.add_argument_group("preview & range")
    g_view.add_argument("--preview", action="store_true",
                        help="Show annotated frames in a live window "
                             "(press q to quit).  Uses matplotlib on macOS.")
    g_view.add_argument("--frame-range", nargs=2, type=int, default=None,
                        metavar=("START", "END"),
                        help="Process only frames START..END (inclusive).")

    g_cal = p.add_argument_group("calibration & ROI")
    g_cal.add_argument("--calibrate", action="store_true",
                       help="Run interactive field calibration, then exit.")
    g_cal.add_argument("--set-roi", action="store_true",
                       help="Interactively define a field ROI polygon, "
                            "save to roi.json, then exit.")
    g_cal.add_argument("--roi-mask-top", type=float, default=None,
                       help="Fraction of frame height to mask at the top.")
    g_cal.add_argument("--roi-mask-bottom", type=float, default=None,
                       help="Fraction of frame height to mask at the bottom.")

    g_disp = p.add_argument_group("display & debug")
    g_disp.add_argument("--debug-filters", action="store_true",
                        help="Draw rejected detections as grey boxes.")
    g_disp.add_argument("--show-staff", action="store_true",
                        help="Annotate staff/coaches (normally hidden).")
    g_disp.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Console logging verbosity (default: INFO).")

    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    """Merge CLI overrides into a :class:`Config`."""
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
    if getattr(args, "half", False):
        overrides["use_fp16"] = True
    if getattr(args, "detect_every_n", None) is not None:
        overrides["detect_every_n"] = args.detect_every_n
    if getattr(args, "output_format", None) is not None:
        overrides["output_format"] = args.output_format
    if getattr(args, "roi_mask_top", None) is not None:
        overrides["roi_mask_top"] = args.roi_mask_top
    if getattr(args, "roi_mask_bottom", None) is not None:
        overrides["roi_mask_bottom"] = args.roi_mask_bottom
    if getattr(args, "debug_filters", False):
        overrides["debug_filters"] = True
    if getattr(args, "show_staff", False):
        overrides["show_staff"] = True
    if getattr(args, "fast", False):
        overrides["fast_mode"] = True
        overrides["yolo_model"] = overrides.get("yolo_model", "yolov8m.pt")
        overrides["detect_every_n"] = overrides.get("detect_every_n", 3)
        overrides["use_pose_estimation"] = False
    return Config(**overrides)


# ── Stage timer ───────────────────────────────────────────────────────

class StageTimer:
    """Accumulate wall-clock timings per pipeline stage."""

    def __init__(self) -> None:
        self._totals: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)
        self._t0: float = 0.0

    def start(self) -> None:
        """Mark the start of a timed section."""
        self._t0 = time.perf_counter()

    def stop(self, stage: str) -> float:
        """Record elapsed time since :meth:`start` under *stage*.

        Returns:
            Elapsed milliseconds.
        """
        elapsed = (time.perf_counter() - self._t0) * 1000.0
        self._totals[stage] += elapsed
        self._counts[stage] += 1
        return elapsed

    def summary(self) -> dict[str, dict[str, float]]:
        """Return ``{stage: {"total_ms": …, "avg_ms": …, "calls": …}}``."""
        out: dict[str, dict[str, float]] = {}
        for stage in self._totals:
            n = self._counts[stage]
            out[stage] = {
                "total_ms": round(self._totals[stage], 1),
                "avg_ms": round(self._totals[stage] / n, 2) if n else 0,
                "calls": n,
            }
        return out


# ── Replay detector ──────────────────────────────────────────────────

class ReplayDetector:
    """Detect instant-replay segments via frame similarity."""

    def __init__(
        self,
        buffer_seconds: float = 5.0,
        fps: float = 30.0,
        threshold: float = 0.97,
        skip_recent_seconds: float = 1.0,
    ) -> None:
        buf_len = max(1, int(buffer_seconds * fps))
        self._buffer: deque[np.ndarray] = deque(maxlen=buf_len)
        self._threshold = threshold
        self._skip_recent = max(1, int(skip_recent_seconds * fps))
        self._small_size: tuple[int, int] = (64, 36)

    def _fingerprint(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, self._small_size, interpolation=cv2.INTER_AREA)

    def is_replay(self, frame: np.ndarray) -> bool:
        fp = self._fingerprint(frame)
        compare_end = len(self._buffer) - self._skip_recent
        if compare_end > 0:
            for i in range(compare_end):
                score = self._similarity(fp, self._buffer[i])
                if score >= self._threshold:
                    self._buffer.append(fp)
                    return True
        self._buffer.append(fp)
        return False

    @staticmethod
    def _similarity(a: np.ndarray, b: np.ndarray) -> float:
        a_f = a.astype(np.float32).ravel()
        b_f = b.astype(np.float32).ravel()
        norm_a = np.linalg.norm(a_f)
        norm_b = np.linalg.norm(b_f)
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 0.0
        return float(np.dot(a_f, b_f) / (norm_a * norm_b))


# ── Data exporter ─────────────────────────────────────────────────────

class DataExporter:
    """Write per-frame per-player rows to CSV or JSON-lines."""

    _CSV_HEADER = [
        "frame", "timestamp", "track_id", "team",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "center_x", "center_y", "field_x", "field_y",
        "speed_mph", "action",
    ]

    def __init__(self, base_path: str, fmt: str) -> None:
        self._fmt = fmt
        suffix = ".csv" if fmt == "csv" else ".jsonl"
        self._path = Path(base_path).with_suffix(suffix)
        self._file = open(self._path, "w", newline="")  # noqa: SIM115
        self._writer: csv.writer | None = None
        if fmt == "csv":
            self._writer = csv.writer(self._file)
            self._writer.writerow(self._CSV_HEADER)
        logger.info("Data export → %s", self._path)

    def write_frame(
        self,
        frame_idx: int,
        fps: float,
        tracks: list[TrackedPlayer],
        team_labels: dict[int, int],
        actions: dict[int, PlayerAction],
        field_positions: dict[int, tuple[float, float]],
    ) -> None:
        ts = frame_idx / fps if fps > 0 else 0.0
        for tp in tracks:
            if tp.track_id == BALL_TRACK_ID or not tp.is_active:
                continue
            pa = actions.get(tp.track_id)
            fp = field_positions.get(tp.track_id)
            row = {
                "frame": frame_idx,
                "timestamp": round(ts, 4),
                "track_id": tp.track_id,
                "team": team_labels.get(tp.track_id),
                "bbox_x1": round(tp.bbox[0], 1),
                "bbox_y1": round(tp.bbox[1], 1),
                "bbox_x2": round(tp.bbox[2], 1),
                "bbox_y2": round(tp.bbox[3], 1),
                "center_x": round(tp.center[0], 1),
                "center_y": round(tp.center[1], 1),
                "field_x": round(fp[0], 2) if fp else None,
                "field_y": round(fp[1], 2) if fp else None,
                "speed_mph": round(pa.speed_mph, 1) if pa and pa.speed_mph is not None else None,
                "action": pa.primary_action if pa else None,
            }
            if self._fmt == "json":
                self._file.write(json.dumps(row) + "\n")
            elif self._writer is not None:
                self._writer.writerow([row[k] for k in self._CSV_HEADER])

    def close(self) -> None:
        self._file.close()
        logger.info("Data export closed: %s", self._path)


# ── Pipeline stats ────────────────────────────────────────────────────

class PipelineStats:
    """Accumulate per-frame statistics for the final report."""

    def __init__(self) -> None:
        self.frames_processed: int = 0
        self.all_track_ids: set[int] = set()
        self.players_per_frame: list[int] = []
        self.track_actions: dict[int, list[str]] = defaultdict(list)
        self.track_teams: dict[int, list[int]] = defaultdict(list)
        self.track_speeds: dict[int, list[float]] = defaultdict(list)
        self.track_positions: dict[int, list[tuple[float, float]]] = defaultdict(list)

    def update(
        self,
        tracks: list[TrackedPlayer],
        team_labels: dict[int, int],
        actions: dict[int, PlayerAction],
        field_positions: dict[int, tuple[float, float]],
    ) -> None:
        player_tracks = [
            t for t in tracks if t.track_id != BALL_TRACK_ID and t.is_active
        ]
        self.frames_processed += 1
        self.players_per_frame.append(len(player_tracks))

        for tp in player_tracks:
            tid = tp.track_id
            self.all_track_ids.add(tid)

            pa = actions.get(tid)
            if pa is not None:
                self.track_actions[tid].append(pa.primary_action)
                if pa.speed_mph is not None:
                    self.track_speeds[tid].append(pa.speed_mph)

            team = team_labels.get(tid)
            if team is not None:
                self.track_teams[tid].append(team)

            fp = field_positions.get(tid)
            if fp is not None:
                self.track_positions[tid].append(fp)

    def build_report(self) -> dict[str, Any]:
        avg_visible = (
            sum(self.players_per_frame) / len(self.players_per_frame)
            if self.players_per_frame else 0
        )

        per_player: list[dict[str, Any]] = []
        for tid in sorted(self.all_track_ids):
            acts = self.track_actions.get(tid, [])
            most_common = Counter(acts).most_common(1)
            teams = self.track_teams.get(tid, [])
            team_mode = Counter(teams).most_common(1)
            speeds = self.track_speeds.get(tid, [])
            positions = self.track_positions.get(tid, [])

            # Action breakdown percentages
            action_pcts: dict[str, float] = {}
            if acts:
                act_counts = Counter(acts)
                total = len(acts)
                action_pcts = {
                    a: round(100.0 * c / total, 1)
                    for a, c in act_counts.most_common()
                }

            total_dist: float | None = None
            if len(positions) >= 2:
                total_dist = sum(
                    math.hypot(
                        positions[i + 1][0] - positions[i][0],
                        positions[i + 1][1] - positions[i][1],
                    )
                    for i in range(len(positions) - 1)
                )

            per_player.append({
                "track_id": tid,
                "team": team_mode[0][0] if team_mode else None,
                "most_common_action": most_common[0][0] if most_common else None,
                "max_speed_mph": round(max(speeds), 1) if speeds else None,
                "total_distance_yards": round(total_dist, 1) if total_dist is not None else None,
                "action_pcts": action_pcts,
            })

        return {
            "frames_processed": self.frames_processed,
            "unique_tracks": len(self.all_track_ids),
            "avg_players_per_frame": round(avg_visible, 1),
            "players": per_player,
        }


# ── Interpolation helper ─────────────────────────────────────────────

def _interpolate_tracks(
    prev_tracks: list[TrackedPlayer],
    next_tracks: list[TrackedPlayer],
    alpha: float,
) -> list[TrackedPlayer]:
    next_map = {t.track_id: t for t in next_tracks}
    prev_map = {t.track_id: t for t in prev_tracks}

    result: list[TrackedPlayer] = []
    for tid, pt in prev_map.items():
        nt = next_map.get(tid)
        if nt is None:
            result.append(pt)
            continue

        cx = pt.center[0] + alpha * (nt.center[0] - pt.center[0])
        cy = pt.center[1] + alpha * (nt.center[1] - pt.center[1])
        bx1 = pt.bbox[0] + alpha * (nt.bbox[0] - pt.bbox[0])
        by1 = pt.bbox[1] + alpha * (nt.bbox[1] - pt.bbox[1])
        bx2 = pt.bbox[2] + alpha * (nt.bbox[2] - pt.bbox[2])
        by2 = pt.bbox[3] + alpha * (nt.bbox[3] - pt.bbox[3])

        result.append(TrackedPlayer(
            track_id=tid,
            bbox=(bx1, by1, bx2, by2),
            confidence=pt.confidence,
            center=(cx, cy),
            velocity=pt.velocity,
            position_history=pt.position_history,
            is_active=True,
        ))

    for tid, nt in next_map.items():
        if tid not in prev_map:
            result.append(nt)

    return result


# ── Logging setup ─────────────────────────────────────────────────────

def _setup_logging(console_level: str, log_dir: str = "output") -> None:
    """Configure root logger: console (tqdm-friendly) + file (detailed)."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # File handler — always DEBUG
    log_path = Path(log_dir) / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(str(log_path), mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    root.addHandler(fh)

    # Console handler — user-chosen level, but WARNING+ during the tqdm
    # progress bar section (managed by callers via _mute_console / _unmute)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(getattr(logging, console_level, logging.INFO))
    ch.setFormatter(logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    ch.name = "console"
    root.addHandler(ch)


def _set_console_level(level: int) -> None:
    """Change the console handler's level (to suppress during tqdm)."""
    for h in logging.getLogger().handlers:
        if getattr(h, "name", None) == "console":
            h.setLevel(level)
            break


# ── Pipeline ──────────────────────────────────────────────────────────

def run_pipeline(
    config: Config,
    *,
    preview: bool = False,
    frame_range: tuple[int, int] | None = None,
) -> None:
    """Execute the full video-processing pipeline."""
    from tqdm import tqdm

    global _interrupted  # noqa: PLW0603
    signal.signal(signal.SIGINT, _on_sigint)

    # ── 0. Pre-flight checks ─────────────────────────────────────
    video_path = Path(config.input_video_path)
    if not video_path.exists():
        print(
            f"\nError: Could not find '{config.input_video_path}'.\n"
            "Place your football video in the project root or use "
            "--input path/to/video.mp4\n",
            file=sys.stderr,
        )
        sys.exit(1)

    if not Path(config.roi_path).exists() and config.use_roi_filter:
        print(
            "Tip: Run with --set-roi to define the playing field and "
            "filter out sideline detections.",
            file=sys.stderr,
        )

    # ── 1. Load model ─────────────────────────────────────────────
    if config.fast_mode:
        logger.info("FAST MODE: model=%s  detect_every_n=%d  pose=off",
                     config.yolo_model, config.detect_every_n)
    logger.info("Loading detector model …")
    try:
        detector = PlayerDetector(config)
    except RuntimeError as exc:
        logger.error("Model load failed: %s", exc)
        sys.exit(1)

    # ── 2. Build components ───────────────────────────────────────
    tracker = PlayerTracker(config)
    team_clf = TeamClassifier(config)
    action_clf = ActionClassifier(config)
    field_mapper = FieldMapper(config)
    annotator = FrameAnnotator(config)
    player_filter = PlayerFilter(config)
    stats = PipelineStats()
    timer = StageTimer()

    play_sm = PlayStateMachine(fps=config.video_fps)
    play_logger = PlayByPlayLogger(fps=config.video_fps)

    field_mapper.load_calibration()
    player_filter.load_roi(config.roi_path)

    replay_det: ReplayDetector | None = None
    if config.replay_detection:
        replay_det = ReplayDetector(
            buffer_seconds=config.replay_buffer_seconds,
            fps=config.video_fps,
            threshold=config.replay_similarity_threshold,
            skip_recent_seconds=config.replay_skip_recent_seconds,
        )

    exporter: DataExporter | None = None
    if config.output_format in ("csv", "json"):
        export_base = str(
            Path(config.output_video_path).with_suffix("")
        ) + "_data"
        exporter = DataExporter(export_base, config.output_format)

    preview_win: _PreviewWindow | None = None
    if preview:
        preview_win = _PreviewWindow()

    # ── 3. Open video I/O ─────────────────────────────────────────
    reader = VideoReader(config.input_video_path)
    config_fps = reader.fps or config.video_fps
    config.video_fps = config_fps

    ensure_directory(os.path.dirname(config.output_video_path))
    writer = VideoWriter(config.output_video_path, config_fps, reader.resolution)
    writer.open()

    start_frame = frame_range[0] if frame_range else 0
    end_frame = frame_range[1] if frame_range else reader.frame_count - 1
    total_frames = end_frame - start_frame + 1

    detect_n = max(1, config.detect_every_n)

    logger.info(
        "Processing frames %d – %d of %d (%.1f fps, %dx%d). "
        "detect_every_n=%d  fp16=%s",
        start_frame, end_frame, reader.frame_count,
        config_fps, *reader.resolution,
        detect_n, config.use_fp16,
    )

    # ── 4. Frame loop (tqdm progress bar) ─────────────────────────
    wall_start = time.monotonic()
    frame_idx = -1

    last_det_tracks: list[TrackedPlayer] = []
    last_rejected: list[Detection] = []
    last_team_labels: dict[int, int] = {}
    last_actions: dict[int, PlayerAction] = {}
    last_field_positions: dict[int, tuple[float, float]] = {}
    last_ball_track: TrackedPlayer | None = None
    frames_since_detect: int = 0
    first_annotated_frame: np.ndarray | None = None

    # Suppress INFO-level console logs during tqdm to keep the bar clean
    _set_console_level(logging.WARNING)

    pbar = tqdm(
        total=total_frames,
        desc="Processing",
        unit="frame",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    try:
        for frame in reader.frames():
            frame_idx += 1

            if frame_idx < start_frame:
                continue
            if frame_idx > end_frame:
                break
            if _interrupted:
                break

            try:
                # ── Replay detection ──────────────────────────
                if replay_det is not None and replay_det.is_replay(frame):
                    logger.debug("Frame %d looks like a replay — skipping.", frame_idx)
                    writer.write(frame)
                    pbar.update(1)
                    continue

                is_detection_frame = (frames_since_detect % detect_n == 0)
                frames_since_detect += 1

                if is_detection_frame:
                    # ── Detection ─────────────────────────────
                    timer.start()
                    persons, balls = detector.detect(frame)
                    timer.stop("detect")

                    # ── Player filtering ──────────────────────
                    timer.start()
                    persons, rejected_dets = player_filter.filter_detections(
                        persons, frame,
                    )
                    timer.stop("filter")

                    # ── Tracking ──────────────────────────────
                    timer.start()
                    active_tracks = tracker.update(
                        persons, balls, frame_shape=frame.shape,
                        frame=frame,
                    )
                    ball_track = tracker.get_track(BALL_TRACK_ID)
                    player_tracks = [
                        t for t in active_tracks
                        if t.track_id != BALL_TRACK_ID
                    ]
                    timer.stop("track")

                    # ── Motion filter update ──────────────────
                    player_filter.update_motion_filter(player_tracks)

                    visible_tracks = [
                        t for t in active_tracks
                        if not player_filter.is_sideline(t.track_id)
                    ]

                    # ── Team classification ───────────────────
                    timer.start()
                    team_labels = team_clf.classify_teams(visible_tracks, frame)
                    if team_clf.is_fitted:
                        annotator.set_team_colors(team_clf.get_team_colors())
                    timer.stop("team_classify")

                    if not config.show_staff:
                        visible_tracks = [
                            t for t in visible_tracks
                            if team_labels.get(t.track_id, -1) != -2
                        ]

                    # ── Play state machine ────────────────────
                    old_play_state = play_sm.state
                    play_sm.update(visible_tracks, frame_idx)
                    if play_sm.state != old_play_state:
                        play_logger.on_state_change(
                            old_play_state, play_sm.state, frame_idx,
                        )

                    # ── Action classification ─────────────────
                    timer.start()
                    actions = action_clf.classify(
                        visible_tracks,
                        ball_track=ball_track,
                        frame=frame,
                        pixels_per_yard=field_mapper.pixels_per_yard,
                        team_labels=team_labels,
                        is_live_play=play_sm.is_live,
                    )
                    timer.stop("action_classify")

                    # ── Play-by-play logging ──────────────────
                    if play_sm.is_live:
                        play_logger.update(
                            frame_idx, actions, ball_track,
                            visible_tracks, team_labels,
                        )

                    # ── Field mapping ─────────────────────────
                    timer.start()
                    field_positions: dict[int, tuple[float, float]] = {}
                    visible_players = [
                        t for t in visible_tracks
                        if t.track_id != BALL_TRACK_ID
                    ]
                    if field_mapper.is_calibrated:
                        for tp in visible_players:
                            fp = field_mapper.map_point(*tp.center)
                            if fp is not None:
                                field_positions[tp.track_id] = fp
                        if ball_track is not None and ball_track.is_active:
                            bp = field_mapper.map_point(*ball_track.center)
                            if bp is not None:
                                field_positions[BALL_TRACK_ID] = bp
                    timer.stop("field_map")

                    last_det_tracks = visible_tracks
                    last_rejected = rejected_dets
                    last_team_labels = team_labels
                    last_actions = actions
                    last_field_positions = field_positions
                    last_ball_track = ball_track

                else:
                    # ── Interpolated frame ────────────────────
                    alpha = (frames_since_detect % detect_n) / detect_n
                    active_tracks = _interpolate_tracks(
                        last_det_tracks, last_det_tracks, alpha,
                    )
                    visible_tracks = active_tracks
                    player_tracks = [
                        t for t in visible_tracks
                        if t.track_id != BALL_TRACK_ID
                    ]
                    rejected_dets = last_rejected
                    team_labels = last_team_labels
                    actions = last_actions
                    field_positions = last_field_positions
                    ball_track = last_ball_track

                # ── Annotation ────────────────────────────────
                timer.start()
                annotated = annotator.annotate(
                    frame,
                    tracks=visible_tracks,
                    team_labels=team_labels,
                    actions=actions,
                    ball_track=ball_track,
                    field_positions=field_positions or None,
                    frame_number=frame_idx,
                )

                if config.debug_filters and rejected_dets:
                    annotated = annotator.draw_rejected(
                        annotated,
                        rejected_dets,
                        sideline_ids=player_filter.sideline_ids,
                        tracks=player_tracks,
                    )

                if config.show_play_state:
                    annotator.draw_play_state(annotated, play_sm.state.value)

                timer.stop("annotate")

                if first_annotated_frame is None:
                    first_annotated_frame = annotated.copy()

                writer.write(annotated)

                stats.update(player_tracks, team_labels, actions, field_positions)

                if exporter is not None:
                    exporter.write_frame(
                        frame_idx, config_fps, active_tracks,
                        team_labels, actions, field_positions,
                    )

                if preview_win is not None:
                    if preview_win.show(annotated):
                        logger.info("Preview quit requested.")
                        break

            except Exception:
                logger.exception("Error processing frame %d — skipping.", frame_idx)
                continue

            pbar.update(1)

            # Detailed progress to log file every 30 frames
            if stats.frames_processed % 30 == 0:
                elapsed = time.monotonic() - wall_start
                proc_fps = stats.frames_processed / elapsed if elapsed > 0 else 0
                team_counts = Counter(team_labels.values())
                logger.info(
                    "Frame %d / %d | %.1f fps | %d active tracks | teams: %s",
                    frame_idx, end_frame, proc_fps,
                    len(player_tracks),
                    dict(team_counts),
                )

    finally:
        pbar.close()
        _set_console_level(logging.DEBUG)

        # ── 5. Cleanup ────────────────────────────────────────────
        writer.release()
        reader.release()
        if exporter is not None:
            exporter.close()
        if preview_win is not None:
            preview_win.close()

        # ── 6. Report ─────────────────────────────────────────────
        report = stats.build_report()
        report["stage_timings"] = timer.summary()
        _print_report(report)

        report_path = Path(config.output_video_path).parent / "game_report.json"
        report_path.write_text(json.dumps(report, indent=2))
        logger.info("Report saved to %s", report_path)

        pbp_path = Path(config.output_video_path).parent / "play_by_play.json"
        play_logger.save(pbp_path)

        # ── 7. HTML dashboard ─────────────────────────────────────
        html_path = Path(config.output_video_path).parent / "report.html"
        try:
            generate_html_report(
                report=report,
                play_by_play_path=pbp_path,
                thumbnail_frame=first_annotated_frame,
                output_path=html_path,
            )
            print(f"\nHTML report: {html_path}")
        except Exception:
            logger.exception("Failed to generate HTML report.")


def _print_report(report: dict[str, Any]) -> None:
    """Pretty-print the game summary to stdout."""
    print("\n" + "=" * 60)
    print("  GAME REPORT")
    print("=" * 60)
    print(f"  Frames processed       : {report['frames_processed']}")
    print(f"  Unique players tracked : {report['unique_tracks']}")
    print(f"  Avg players / frame    : {report['avg_players_per_frame']}")
    print("-" * 60)

    for p in report.get("players", []):
        parts = [f"  Track #{p['track_id']:>3d}"]
        if p["team"] is not None:
            if p["team"] == -1:
                label = "Ref"
            elif p["team"] == -2:
                label = "Staff"
            else:
                label = f"Team {p['team']}"
            parts.append(f"  {label:<8s}")
        else:
            parts.append(f"  {'?':<8s}")
        if p["most_common_action"]:
            parts.append(f"  action={p['most_common_action']:<16s}")
        if p["max_speed_mph"] is not None:
            parts.append(f"  max {p['max_speed_mph']:5.1f} mph")
        if p["total_distance_yards"] is not None:
            parts.append(f"  dist {p['total_distance_yards']:6.1f} yd")
        print("".join(parts))

    print("-" * 60)

    timings = report.get("stage_timings", {})
    if timings:
        print("  Stage timings (avg ms/call):")
        for stage, info in sorted(timings.items()):
            print(f"    {stage:<18s}: {info['avg_ms']:7.2f} ms  "
                  f"({info['calls']} calls, {info['total_ms']:.0f} ms total)")

    print("=" * 60 + "\n")


# ── Entry point ───────────────────────────────────────────────────────

def main() -> None:
    """Parse CLI arguments and launch the pipeline."""
    args = parse_args()

    _setup_logging(args.log_level)

    config = build_config(args)

    # Device advisory messages
    if config.device == "cpu" and args.device is None:
        import torch
        if not torch.cuda.is_available():
            mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            if not mps_ok:
                print(
                    "\nNote: No GPU detected, running on CPU. "
                    "This will be slow. Expect ~3 FPS.\n",
                    file=sys.stderr,
                )

    if config.fast_mode:
        print(
            f"Fast mode enabled: model={config.yolo_model}, "
            f"detect_every_n={config.detect_every_n}, pose=off. "
            "Expect ~3x speed improvement.",
            file=sys.stderr,
        )

    if args.calibrate:
        FieldMapper.run_interactive_calibration(
            video_path=config.input_video_path,
            output_json=config.calibration_path,
        )
        return

    if getattr(args, "set_roi", False):
        PlayerFilter.run_interactive_roi(
            video_path=config.input_video_path,
            output_json=config.roi_path,
        )
        return

    logger.info("device=%s  model=%s  fp16=%s", config.device, config.yolo_model, config.use_fp16)
    logger.info("input=%s  output=%s", config.input_video_path, config.output_video_path)

    fr = None
    if args.frame_range:
        fr = (args.frame_range[0], args.frame_range[1])

    run_pipeline(config, preview=args.preview, frame_range=fr)


if __name__ == "__main__":
    main()
