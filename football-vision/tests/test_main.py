"""Tests for the CLI and pipeline orchestration in main.py."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from main import (
    DataExporter,
    PipelineStats,
    ReplayDetector,
    StageTimer,
    _interpolate_tracks,
    _print_report,
    build_config,
    parse_args,
)
from src.action_classifier import PlayerAction
from src.tracking import BALL_TRACK_ID, TrackedPlayer


# ── CLI argument parsing ──────────────────────────────────────────────


class TestParseArgs:
    def test_defaults(self) -> None:
        ns = parse_args([])
        assert ns.input is None
        assert ns.preview is False
        assert ns.calibrate is False
        assert ns.frame_range is None
        assert ns.half is False
        assert ns.detect_every_n is None
        assert ns.output_format is None
        assert ns.fast is False
        assert ns.show_staff is False

    def test_input_output(self) -> None:
        ns = parse_args(["--input", "vid.mp4", "--output", "out.mp4"])
        assert ns.input == "vid.mp4"
        assert ns.output == "out.mp4"

    def test_preview_flag(self) -> None:
        ns = parse_args(["--preview"])
        assert ns.preview is True

    def test_calibrate_flag(self) -> None:
        ns = parse_args(["--calibrate"])
        assert ns.calibrate is True

    def test_frame_range(self) -> None:
        ns = parse_args(["--frame-range", "100", "500"])
        assert ns.frame_range == [100, 500]

    def test_log_level(self) -> None:
        ns = parse_args(["--log-level", "DEBUG"])
        assert ns.log_level == "DEBUG"

    def test_confidence(self) -> None:
        ns = parse_args(["--confidence", "0.7"])
        assert ns.confidence == pytest.approx(0.7)

    def test_half_flag(self) -> None:
        ns = parse_args(["--half"])
        assert ns.half is True

    def test_detect_every_n(self) -> None:
        ns = parse_args(["--detect-every-n", "3"])
        assert ns.detect_every_n == 3

    def test_output_format_csv(self) -> None:
        ns = parse_args(["--output-format", "csv"])
        assert ns.output_format == "csv"

    def test_output_format_json(self) -> None:
        ns = parse_args(["--output-format", "json"])
        assert ns.output_format == "json"

    def test_roi_mask_flags(self) -> None:
        ns = parse_args(["--roi-mask-top", "0.1", "--roi-mask-bottom", "0.15"])
        assert ns.roi_mask_top == pytest.approx(0.1)
        assert ns.roi_mask_bottom == pytest.approx(0.15)

    def test_fast_flag(self) -> None:
        ns = parse_args(["--fast"])
        assert ns.fast is True

    def test_show_staff_flag(self) -> None:
        ns = parse_args(["--show-staff"])
        assert ns.show_staff is True


# ── Config building ──────────────────────────────────────────────────


class TestBuildConfig:
    def test_no_overrides(self) -> None:
        ns = parse_args([])
        cfg = build_config(ns)
        assert cfg.input_video_path == "sample.mp4"

    def test_overrides(self) -> None:
        ns = parse_args(["--input", "game.mp4", "--device", "cpu"])
        cfg = build_config(ns)
        assert cfg.input_video_path == "game.mp4"
        assert cfg.device == "cpu"

    def test_half_override(self) -> None:
        ns = parse_args(["--half"])
        cfg = build_config(ns)
        assert cfg.use_fp16 is True

    def test_detect_every_n_override(self) -> None:
        ns = parse_args(["--detect-every-n", "4"])
        cfg = build_config(ns)
        assert cfg.detect_every_n == 4

    def test_output_format_override(self) -> None:
        ns = parse_args(["--output-format", "csv"])
        cfg = build_config(ns)
        assert cfg.output_format == "csv"

    def test_roi_mask_override(self) -> None:
        ns = parse_args(["--roi-mask-top", "0.1", "--roi-mask-bottom", "0.15"])
        cfg = build_config(ns)
        assert cfg.roi_mask_top == pytest.approx(0.1)
        assert cfg.roi_mask_bottom == pytest.approx(0.15)

    def test_fast_mode_overrides(self) -> None:
        ns = parse_args(["--fast"])
        cfg = build_config(ns)
        assert cfg.fast_mode is True
        assert cfg.yolo_model == "yolov8m.pt"
        assert cfg.detect_every_n == 3
        assert cfg.use_pose_estimation is False

    def test_fast_mode_respects_explicit_model(self) -> None:
        ns = parse_args(["--fast", "--model", "yolov8n.pt"])
        cfg = build_config(ns)
        assert cfg.yolo_model == "yolov8n.pt"

    def test_show_staff_override(self) -> None:
        ns = parse_args(["--show-staff"])
        cfg = build_config(ns)
        assert cfg.show_staff is True


# ── PipelineStats ─────────────────────────────────────────────────────


def _make_track(tid: int, cx: float = 100, cy: float = 100) -> TrackedPlayer:
    return TrackedPlayer(
        track_id=tid,
        bbox=(cx - 10, cy - 10, cx + 10, cy + 10),
        confidence=0.9,
        center=(cx, cy),
    )


class TestPipelineStats:
    def test_empty_report(self) -> None:
        stats = PipelineStats()
        report = stats.build_report()
        assert report["frames_processed"] == 0
        assert report["unique_tracks"] == 0
        assert report["avg_players_per_frame"] == 0

    def test_single_update(self) -> None:
        stats = PipelineStats()
        t1 = _make_track(1)
        t2 = _make_track(2)
        actions = {
            1: PlayerAction("walking", 0.9, speed_mph=3.0, is_near_ball=False),
            2: PlayerAction("sprinting", 0.8, speed_mph=15.0, is_near_ball=True),
        }
        teams = {1: 0, 2: 1}
        positions = {1: (10.0, 20.0), 2: (50.0, 30.0)}
        stats.update([t1, t2], teams, actions, positions)

        report = stats.build_report()
        assert report["frames_processed"] == 1
        assert report["unique_tracks"] == 2
        assert report["avg_players_per_frame"] == 2.0
        assert len(report["players"]) == 2

    def test_tracks_accumulate_across_updates(self) -> None:
        stats = PipelineStats()
        t1 = _make_track(1)
        t2 = _make_track(2)
        t3 = _make_track(3)

        stats.update([t1], {1: 0}, {}, {})
        stats.update([t2, t3], {2: 1, 3: 1}, {}, {})

        report = stats.build_report()
        assert report["unique_tracks"] == 3
        assert report["frames_processed"] == 2
        assert report["avg_players_per_frame"] == 1.5

    def test_ball_excluded_from_player_count(self) -> None:
        stats = PipelineStats()
        ball = _make_track(BALL_TRACK_ID)
        t1 = _make_track(1)
        stats.update([t1, ball], {}, {}, {})
        report = stats.build_report()
        assert report["unique_tracks"] == 1

    def test_distance_calculation(self) -> None:
        stats = PipelineStats()
        t1 = _make_track(1, cx=0, cy=0)
        stats.update([t1], {}, {}, {1: (0.0, 0.0)})
        t1b = _make_track(1, cx=10, cy=0)
        stats.update([t1b], {}, {}, {1: (3.0, 0.0)})
        t1c = _make_track(1, cx=20, cy=0)
        stats.update([t1c], {}, {}, {1: (6.0, 0.0)})
        report = stats.build_report()
        player = report["players"][0]
        assert player["total_distance_yards"] == pytest.approx(6.0, abs=0.1)

    def test_max_speed(self) -> None:
        stats = PipelineStats()
        t = _make_track(1)
        for mph in [5.0, 12.0, 8.0]:
            stats.update(
                [t], {},
                {1: PlayerAction("walk", 0.9, speed_mph=mph, is_near_ball=False)},
                {},
            )
        report = stats.build_report()
        assert report["players"][0]["max_speed_mph"] == 12.0

    def test_most_common_action(self) -> None:
        stats = PipelineStats()
        t = _make_track(1)
        for act in ["walking", "jogging", "walking", "walking", "sprinting"]:
            stats.update(
                [t], {},
                {1: PlayerAction(act, 0.9, is_near_ball=False)},
                {},
            )
        report = stats.build_report()
        assert report["players"][0]["most_common_action"] == "walking"

    def test_action_percentages(self) -> None:
        stats = PipelineStats()
        t = _make_track(1)
        for act in ["walking", "walking", "walking", "sprinting"]:
            stats.update(
                [t], {},
                {1: PlayerAction(act, 0.9, is_near_ball=False)},
                {},
            )
        report = stats.build_report()
        pcts = report["players"][0]["action_pcts"]
        assert pcts["walking"] == pytest.approx(75.0)
        assert pcts["sprinting"] == pytest.approx(25.0)


# ── Report printing ──────────────────────────────────────────────────


class TestReportPrinting:
    def test_print_report_no_crash(self, capsys: pytest.CaptureFixture[str]) -> None:
        report = {
            "frames_processed": 100,
            "unique_tracks": 5,
            "avg_players_per_frame": 4.2,
            "players": [
                {
                    "track_id": 1, "team": 0,
                    "most_common_action": "walking",
                    "max_speed_mph": 3.5, "total_distance_yards": 45.2,
                },
                {
                    "track_id": 2, "team": None,
                    "most_common_action": None,
                    "max_speed_mph": None, "total_distance_yards": None,
                },
            ],
        }
        _print_report(report)
        out = capsys.readouterr().out
        assert "GAME REPORT" in out
        assert "Track #  1" in out
        assert "Team 0" in out

    def test_report_with_timings(self, capsys: pytest.CaptureFixture[str]) -> None:
        report = {
            "frames_processed": 10,
            "unique_tracks": 1,
            "avg_players_per_frame": 1.0,
            "players": [],
            "stage_timings": {
                "detect": {"total_ms": 500.0, "avg_ms": 50.0, "calls": 10},
            },
        }
        _print_report(report)
        out = capsys.readouterr().out
        assert "detect" in out
        assert "50.00" in out

    def test_report_json_serializable(self) -> None:
        stats = PipelineStats()
        t = _make_track(1)
        stats.update(
            [t], {1: 0},
            {1: PlayerAction("walking", 0.9, speed_mph=3.0, is_near_ball=False)},
            {1: (10.0, 20.0)},
        )
        report = stats.build_report()
        blob = json.dumps(report)
        parsed = json.loads(blob)
        assert parsed["unique_tracks"] == 1


# ── StageTimer ────────────────────────────────────────────────────────


class TestStageTimer:
    def test_basic_timing(self) -> None:
        timer = StageTimer()
        timer.start()
        time.sleep(0.01)
        elapsed = timer.stop("test")
        assert elapsed > 0

    def test_accumulation(self) -> None:
        timer = StageTimer()
        for _ in range(3):
            timer.start()
            timer.stop("stage_a")
        summary = timer.summary()
        assert summary["stage_a"]["calls"] == 3
        assert summary["stage_a"]["total_ms"] >= 0

    def test_multiple_stages(self) -> None:
        timer = StageTimer()
        timer.start()
        timer.stop("detect")
        timer.start()
        timer.stop("track")
        summary = timer.summary()
        assert "detect" in summary
        assert "track" in summary


# ── ReplayDetector ────────────────────────────────────────────────────


class TestReplayDetector:
    def test_first_frame_never_replay(self) -> None:
        det = ReplayDetector(buffer_seconds=1, fps=10, threshold=0.99,
                             skip_recent_seconds=0.3)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        assert det.is_replay(frame) is False

    def test_consecutive_identical_not_replay(self) -> None:
        """Consecutive identical frames should NOT be flagged — they are
        within the skip_recent window."""
        det = ReplayDetector(buffer_seconds=2, fps=10, threshold=0.95,
                             skip_recent_seconds=0.5)
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        det.is_replay(frame)
        assert det.is_replay(frame.copy()) is False

    def test_old_identical_frame_is_replay(self) -> None:
        """A frame matching one from >skip_recent ago IS a replay."""
        det = ReplayDetector(buffer_seconds=5, fps=10, threshold=0.90,
                             skip_recent_seconds=0.2)
        target = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        det.is_replay(target)
        for _ in range(5):
            diff = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            det.is_replay(diff)
        assert det.is_replay(target.copy()) is True

    def test_different_frame_not_replay(self) -> None:
        det = ReplayDetector(buffer_seconds=1, fps=10, threshold=0.95,
                             skip_recent_seconds=0.1)
        f1 = np.zeros((100, 100, 3), dtype=np.uint8)
        f2 = np.full((100, 100, 3), 255, dtype=np.uint8)
        det.is_replay(f1)
        assert det.is_replay(f2) is False


# ── Track interpolation ──────────────────────────────────────────────


class TestInterpolation:
    def test_identity_at_zero(self) -> None:
        t1 = _make_track(1, cx=0, cy=0)
        t2 = _make_track(1, cx=100, cy=100)
        result = _interpolate_tracks([t1], [t2], alpha=0.0)
        assert len(result) == 1
        assert result[0].center == pytest.approx((0.0, 0.0))

    def test_midpoint(self) -> None:
        t1 = _make_track(1, cx=0, cy=0)
        t2 = _make_track(1, cx=100, cy=100)
        result = _interpolate_tracks([t1], [t2], alpha=0.5)
        assert result[0].center == pytest.approx((50.0, 50.0))

    def test_unmatched_tracks_preserved(self) -> None:
        t1 = _make_track(1, cx=0, cy=0)
        t2 = _make_track(2, cx=100, cy=100)
        result = _interpolate_tracks([t1], [t2], alpha=0.5)
        ids = {t.track_id for t in result}
        assert ids == {1, 2}


# ── DataExporter ──────────────────────────────────────────────────────


class TestDataExporter:
    def test_csv_export(self, tmp_path: Path) -> None:
        base = str(tmp_path / "test_out")
        exp = DataExporter(base, "csv")
        t = _make_track(1, cx=50, cy=50)
        exp.write_frame(
            0, 30.0, [t], {1: 0},
            {1: PlayerAction("walking", 0.9, speed_mph=3.0, is_near_ball=False)},
            {1: (10.0, 20.0)},
        )
        exp.close()
        path = Path(base).with_suffix(".csv")
        text = path.read_text()
        lines = text.strip().split("\n")
        assert len(lines) == 2
        assert "track_id" in lines[0]
        assert "walking" in lines[1]

    def test_json_export(self, tmp_path: Path) -> None:
        base = str(tmp_path / "test_out")
        exp = DataExporter(base, "json")
        t = _make_track(1, cx=50, cy=50)
        exp.write_frame(
            5, 30.0, [t], {1: 1},
            {1: PlayerAction("sprinting", 0.8, speed_mph=15.0, is_near_ball=True)},
            {},
        )
        exp.close()
        path = Path(base).with_suffix(".jsonl")
        row = json.loads(path.read_text().strip())
        assert row["frame"] == 5
        assert row["action"] == "sprinting"
        assert row["team"] == 1

    def test_ball_excluded(self, tmp_path: Path) -> None:
        base = str(tmp_path / "test_out")
        exp = DataExporter(base, "csv")
        ball = _make_track(BALL_TRACK_ID)
        exp.write_frame(0, 30.0, [ball], {}, {}, {})
        exp.close()
        path = Path(base).with_suffix(".csv")
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 1  # header only


# ── HTML report ──────────────────────────────────────────────────────


class TestHTMLReport:
    def test_generates_html(self, tmp_path: Path) -> None:
        from src.report import generate_html_report

        report = {
            "frames_processed": 100,
            "unique_tracks": 5,
            "avg_players_per_frame": 4.2,
            "players": [
                {
                    "track_id": 1, "team": 0,
                    "most_common_action": "walking",
                    "max_speed_mph": 3.5,
                    "total_distance_yards": 45.2,
                    "action_pcts": {"walking": 60.0, "jogging": 40.0},
                },
            ],
            "stage_timings": {
                "detect": {"total_ms": 500.0, "avg_ms": 50.0, "calls": 10},
            },
        }
        pbp = tmp_path / "play_by_play.json"
        pbp.write_text(json.dumps({"plays": []}))

        out = tmp_path / "report.html"
        result = generate_html_report(report, pbp, output_path=out)
        assert result.exists()
        html = result.read_text()
        assert "Football Vision" in html
        assert "#1" in html
        assert "walking" in html

    def test_with_thumbnail(self, tmp_path: Path) -> None:
        from src.report import generate_html_report

        report = {
            "frames_processed": 10,
            "unique_tracks": 0,
            "avg_players_per_frame": 0,
            "players": [],
            "stage_timings": {},
        }
        pbp = tmp_path / "play_by_play.json"
        pbp.write_text(json.dumps({"plays": []}))

        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        out = tmp_path / "report.html"
        result = generate_html_report(report, pbp, thumbnail_frame=frame,
                                      output_path=out)
        html = result.read_text()
        assert "data:image/jpeg;base64," in html

    def test_missing_pbp_file(self, tmp_path: Path) -> None:
        from src.report import generate_html_report

        report = {
            "frames_processed": 0, "unique_tracks": 0,
            "avg_players_per_frame": 0, "players": [],
            "stage_timings": {},
        }
        out = tmp_path / "report.html"
        result = generate_html_report(
            report, tmp_path / "nonexistent.json", output_path=out,
        )
        assert result.exists()


# ── Config device detection ──────────────────────────────────────────


class TestConfigDevice:
    def test_default_device_is_string(self) -> None:
        from config import Config
        cfg = Config()
        assert cfg.device in ("cpu", "cuda", "mps")
