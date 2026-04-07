"""Unit tests for the player filter module."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from config import Config
from src.detection import Detection
from src.player_filter import PlayerFilter


# ── Helpers ──────────────────────────────────────────────────────────

def _make_det(
    x1: float, y1: float, x2: float, y2: float,
    conf: float = 0.9,
) -> Detection:
    return Detection(bbox=(x1, y1, x2, y2), confidence=conf,
                     class_id=0, class_name="person")


def _green_frame(h: int = 480, w: int = 640) -> np.ndarray:
    """Solid grass-green BGR frame."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (0, 128, 0)
    return frame


def _grey_frame(h: int = 480, w: int = 640) -> np.ndarray:
    """Solid grey BGR frame (no grass)."""
    frame = np.full((h, w, 3), 128, dtype=np.uint8)
    return frame


class _FakeTrack:
    """Minimal stub matching TrackedPlayer fields used by PlayerFilter."""

    def __init__(
        self, track_id: int, velocity: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.track_id = track_id
        self.velocity = velocity
        self.bbox = (100.0, 100.0, 150.0, 200.0)
        self.center = (125.0, 150.0)
        self.confidence = 0.9
        self.is_active = True


# ── Config fixture ───────────────────────────────────────────────────

@pytest.fixture()
def cfg() -> Config:
    return Config(
        device="cpu",
        use_roi_filter=True,
        use_size_filter=True,
        use_ground_color_filter=True,
        use_motion_filter=True,
    )


# ── ROI filter ───────────────────────────────────────────────────────

class TestROIFilter:
    def test_no_roi_accepts_all(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        det = _make_det(100, 100, 200, 300)
        accepted, rejected = pf.filter_detections([det], _green_frame())
        assert len(accepted) == 1
        assert len(rejected) == 0

    def test_inside_roi_accepted(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        pf._roi_polygon = np.array(
            [[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.float32,
        )
        det = _make_det(100, 100, 200, 300)
        accepted, _ = pf.filter_detections([det], _green_frame())
        assert len(accepted) == 1

    def test_outside_roi_rejected(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        pf._roi_polygon = np.array(
            [[0, 0], [50, 0], [50, 50], [0, 50]], dtype=np.float32,
        )
        det = _make_det(200, 200, 300, 400)
        accepted, rejected = pf.filter_detections([det], _green_frame())
        assert len(accepted) == 0
        assert len(rejected) == 1

    def test_load_roi_from_json(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}, f)
            tmp_path = f.name

        assert pf.load_roi(tmp_path) is True
        assert pf.has_roi
        Path(tmp_path).unlink()

    def test_load_roi_missing_file(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        assert pf.load_roi("/nonexistent/roi.json") is False
        assert not pf.has_roi

    def test_roi_disabled_ignores_polygon(self) -> None:
        cfg = Config(device="cpu", use_roi_filter=False)
        pf = PlayerFilter(cfg)
        pf._roi_polygon = np.array(
            [[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32,
        )
        det = _make_det(200, 200, 300, 400)
        accepted, _ = pf.filter_detections([det], _green_frame())
        assert len(accepted) == 1


# ── Size filter ──────────────────────────────────────────────────────

class TestSizeFilter:
    def test_no_rejection_during_warmup(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        det = _make_det(0, 0, 10, 10)
        accepted, rejected = pf.filter_detections([det], _green_frame())
        assert len(accepted) == 1
        assert len(rejected) == 0

    def test_rejects_tiny_after_warmup(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        normal = _make_det(0, 0, 100, 200)
        frame = _green_frame()
        for _ in range(35):
            pf.filter_detections([normal], frame)

        tiny = _make_det(0, 0, 5, 5)
        accepted, rejected = pf.filter_detections([tiny], frame)
        assert len(rejected) == 1

    def test_rejects_huge_after_warmup(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        normal = _make_det(0, 0, 100, 200)
        frame = _green_frame()
        for _ in range(35):
            pf.filter_detections([normal], frame)

        huge = _make_det(0, 0, 600, 450)
        accepted, rejected = pf.filter_detections([huge], frame)
        assert len(rejected) == 1

    def test_accepts_similar_size(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        normal = _make_det(0, 0, 100, 200)
        frame = _green_frame()
        for _ in range(35):
            pf.filter_detections([normal], frame)

        similar = _make_det(10, 10, 105, 195)
        accepted, _ = pf.filter_detections([similar], frame)
        assert len(accepted) == 1

    def test_size_disabled(self) -> None:
        cfg = Config(device="cpu", use_size_filter=False)
        pf = PlayerFilter(cfg)
        normal = _make_det(0, 0, 100, 200)
        frame = _green_frame()
        for _ in range(35):
            pf.filter_detections([normal], frame)

        tiny = _make_det(0, 0, 2, 2)
        accepted, _ = pf.filter_detections([tiny], frame)
        assert len(accepted) == 1


# ── Ground colour filter ─────────────────────────────────────────────

class TestGroundColorFilter:
    def test_accepts_on_grass(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        det = _make_det(100, 100, 200, 300)
        accepted, _ = pf.filter_detections([det], _green_frame(480, 640))
        assert len(accepted) == 1

    def test_rejects_on_grey(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        det = _make_det(100, 100, 200, 300)
        accepted, rejected = pf.filter_detections([det], _grey_frame(480, 640))
        assert len(rejected) == 1

    def test_ground_filter_disabled(self) -> None:
        cfg = Config(device="cpu", use_ground_color_filter=False)
        pf = PlayerFilter(cfg)
        det = _make_det(100, 100, 200, 300)
        accepted, _ = pf.filter_detections([det], _grey_frame())
        assert len(accepted) == 1


# ── Motion filter ────────────────────────────────────────────────────

class TestMotionFilter:
    def test_moving_track_not_sideline(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        track = _FakeTrack(1, velocity=(5.0, 3.0))
        pf.update_motion_filter([track])  # type: ignore[arg-type]
        assert not pf.is_sideline(1)

    def test_stationary_flagged_after_timeout(self, cfg: Config) -> None:
        cfg_fast = Config(
            device="cpu",
            use_motion_filter=True,
            stationary_timeout_frames=5,
            stationary_threshold=0.5,
        )
        pf = PlayerFilter(cfg_fast)
        track = _FakeTrack(1, velocity=(0.1, 0.1))
        for _ in range(10):
            pf.update_motion_filter([track])  # type: ignore[arg-type]
        assert pf.is_sideline(1)

    def test_resumes_when_moving(self, cfg: Config) -> None:
        cfg_fast = Config(
            device="cpu",
            use_motion_filter=True,
            stationary_timeout_frames=3,
        )
        pf = PlayerFilter(cfg_fast)
        still = _FakeTrack(1, velocity=(0.0, 0.0))
        for _ in range(5):
            pf.update_motion_filter([still])  # type: ignore[arg-type]
        assert pf.is_sideline(1)

        moving = _FakeTrack(1, velocity=(5.0, 5.0))
        pf.update_motion_filter([moving])  # type: ignore[arg-type]
        assert not pf.is_sideline(1)

    def test_motion_disabled(self) -> None:
        cfg = Config(device="cpu", use_motion_filter=False)
        pf = PlayerFilter(cfg)
        track = _FakeTrack(1, velocity=(0.0, 0.0))
        for _ in range(200):
            pf.update_motion_filter([track])  # type: ignore[arg-type]
        assert not pf.is_sideline(1)

    def test_stale_tracks_cleaned(self) -> None:
        cfg = Config(device="cpu", use_motion_filter=True,
                     stationary_timeout_frames=3)
        pf = PlayerFilter(cfg)
        still = _FakeTrack(1, velocity=(0.0, 0.0))
        for _ in range(5):
            pf.update_motion_filter([still])  # type: ignore[arg-type]
        assert pf.is_sideline(1)

        pf.update_motion_filter([])  # type: ignore[arg-type]
        assert not pf.is_sideline(1)


# ── Sideline IDs property ────────────────────────────────────────────

class TestSidelineIds:
    def test_returns_copy(self, cfg: Config) -> None:
        pf = PlayerFilter(cfg)
        ids = pf.sideline_ids
        ids.add(999)
        assert 999 not in pf.sideline_ids


# ── Combined filters ─────────────────────────────────────────────────

class TestCombinedFilters:
    def test_all_filters_applied(self) -> None:
        cfg = Config(
            device="cpu",
            use_roi_filter=True,
            use_size_filter=True,
            use_ground_color_filter=True,
            use_motion_filter=True,
        )
        pf = PlayerFilter(cfg)
        pf._roi_polygon = np.array(
            [[50, 50], [300, 50], [300, 400], [50, 400]], dtype=np.float32,
        )

        inside = _make_det(100, 100, 200, 300)
        outside = _make_det(400, 400, 500, 450)

        frame = _green_frame()
        accepted, rejected = pf.filter_detections(
            [inside, outside], frame,
        )
        assert len(accepted) == 1
        assert len(rejected) == 1
