"""Unit tests for the field mapper module."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from config import Config
from src.field_mapper import (
    FieldMapper,
    _deduplicate_points,
    _line_intersection,
    _segment_angle_diff,
)


# ── Helpers ──────────────────────────────────────────────────────────

# Simple affine-like mapping for tests: a rectangle in pixel space maps
# to a rectangle in field space.  No perspective distortion.

PIXEL_CORNERS = np.array([
    [100.0, 100.0],
    [900.0, 100.0],
    [900.0, 500.0],
    [100.0, 500.0],
])

FIELD_CORNERS = np.array([
    [0.0,  0.0],
    [100.0, 0.0],
    [100.0, 53.3],
    [0.0,  53.3],
])


@pytest.fixture
def config() -> Config:
    return Config(device="cpu")


@pytest.fixture
def mapper(config: Config) -> FieldMapper:
    fm = FieldMapper(config)
    fm.calibrate_manual(PIXEL_CORNERS, FIELD_CORNERS)
    return fm


@pytest.fixture
def uncalibrated(config: Config) -> FieldMapper:
    return FieldMapper(config)


# ── Calibration ──────────────────────────────────────────────────────

class TestCalibration:
    def test_calibrate_manual_success(self, config: Config) -> None:
        fm = FieldMapper(config)
        assert fm.calibrate_manual(PIXEL_CORNERS, FIELD_CORNERS) is True
        assert fm.is_calibrated

    def test_too_few_points(self, config: Config) -> None:
        fm = FieldMapper(config)
        assert fm.calibrate_manual(PIXEL_CORNERS[:3], FIELD_CORNERS[:3]) is False
        assert not fm.is_calibrated

    def test_mismatched_counts(self, config: Config) -> None:
        fm = FieldMapper(config)
        assert fm.calibrate_manual(PIXEL_CORNERS, FIELD_CORNERS[:3]) is False

    def test_pixels_per_yard(self, mapper: FieldMapper) -> None:
        ppy = mapper.pixels_per_yard
        assert ppy is not None
        assert ppy > 0


# ── Point mapping ────────────────────────────────────────────────────

class TestPointMapping:
    def test_corner_roundtrip(self, mapper: FieldMapper) -> None:
        """Pixel corners should map to the expected field corners."""
        for px, fd in zip(PIXEL_CORNERS, FIELD_CORNERS):
            result = mapper.map_point(px[0], px[1])
            assert result is not None
            assert result[0] == pytest.approx(fd[0], abs=0.5)
            assert result[1] == pytest.approx(fd[1], abs=0.5)

    def test_map_points_batch(self, mapper: FieldMapper) -> None:
        result = mapper.map_points(PIXEL_CORNERS)
        assert result is not None
        assert result.shape == (4, 2)
        np.testing.assert_allclose(result, FIELD_CORNERS, atol=0.5)

    def test_pixel_to_field_alias(self, mapper: FieldMapper) -> None:
        result = mapper.pixel_to_field(PIXEL_CORNERS)
        assert result is not None
        np.testing.assert_allclose(result, FIELD_CORNERS, atol=0.5)

    def test_field_to_pixel(self, mapper: FieldMapper) -> None:
        result = mapper.field_to_pixel(FIELD_CORNERS)
        assert result is not None
        np.testing.assert_allclose(result, PIXEL_CORNERS, atol=1.0)

    def test_roundtrip_pixel_field_pixel(self, mapper: FieldMapper) -> None:
        field = mapper.pixel_to_field(PIXEL_CORNERS)
        assert field is not None
        back = mapper.field_to_pixel(field)
        assert back is not None
        np.testing.assert_allclose(back, PIXEL_CORNERS, atol=1.0)

    def test_midfield_point(self, mapper: FieldMapper) -> None:
        mid_px = ((PIXEL_CORNERS[0] + PIXEL_CORNERS[2]) / 2)
        result = mapper.map_point(mid_px[0], mid_px[1])
        assert result is not None
        assert result[0] == pytest.approx(50.0, abs=1.0)
        assert result[1] == pytest.approx(26.65, abs=1.0)


# ── Distance and speed ───────────────────────────────────────────────

class TestDistanceSpeed:
    def test_map_distance(self, mapper: FieldMapper) -> None:
        d = mapper.map_distance(
            PIXEL_CORNERS[0][0], PIXEL_CORNERS[0][1],
            PIXEL_CORNERS[1][0], PIXEL_CORNERS[1][1],
        )
        assert d is not None
        assert d == pytest.approx(100.0, abs=1.0)

    def test_map_distance_diagonal(self, mapper: FieldMapper) -> None:
        d = mapper.map_distance(
            PIXEL_CORNERS[0][0], PIXEL_CORNERS[0][1],
            PIXEL_CORNERS[2][0], PIXEL_CORNERS[2][1],
        )
        assert d is not None
        expected = math.hypot(100.0, 53.3)
        assert d == pytest.approx(expected, abs=1.0)

    def test_map_speed(self, mapper: FieldMapper) -> None:
        mph = mapper.map_speed(pixels_per_frame=8.0, fps=30.0)
        assert mph is not None
        assert mph > 0

    def test_map_speed_default_fps(self, mapper: FieldMapper) -> None:
        mph = mapper.map_speed(pixels_per_frame=8.0)
        assert mph is not None


# ── Uncalibrated returns None ────────────────────────────────────────

class TestUncalibrated:
    def test_map_point_none(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.map_point(500, 300) is None

    def test_map_points_none(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.map_points(PIXEL_CORNERS) is None

    def test_map_distance_none(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.map_distance(0, 0, 100, 100) is None

    def test_map_speed_none(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.map_speed(10.0, 30.0) is None

    def test_field_to_pixel_none(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.field_to_pixel(FIELD_CORNERS) is None

    def test_pixels_per_yard_none(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.pixels_per_yard is None

    def test_is_calibrated_false(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.is_calibrated is False


# ── Save / load calibration ──────────────────────────────────────────

class TestSerialization:
    def test_save_and_load(self, mapper: FieldMapper, tmp_path: Path) -> None:
        json_path = tmp_path / "calib.json"
        mapper.save_calibration(json_path)
        assert json_path.exists()

        data = json.loads(json_path.read_text())
        assert "pixel_points" in data
        assert "field_points" in data
        assert "created_at" in data

        fm2 = FieldMapper(mapper.config)
        assert fm2.load_calibration(json_path) is True
        assert fm2.is_calibrated

        result = fm2.map_point(PIXEL_CORNERS[0][0], PIXEL_CORNERS[0][1])
        assert result is not None
        assert result[0] == pytest.approx(0.0, abs=0.5)

    def test_load_missing_file(self, uncalibrated: FieldMapper) -> None:
        assert uncalibrated.load_calibration("/nonexistent/path.json") is False

    def test_load_corrupt_file(
        self, uncalibrated: FieldMapper, tmp_path: Path
    ) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("not valid json {{{")
        assert uncalibrated.load_calibration(bad) is False

    def test_save_no_calibration(
        self, uncalibrated: FieldMapper, tmp_path: Path
    ) -> None:
        json_path = tmp_path / "empty.json"
        uncalibrated.save_calibration(json_path)
        assert not json_path.exists()


# ── Auto-calibration (experimental) ──────────────────────────────────

class TestAutoCalibration:
    def test_blank_frame_fails(self, uncalibrated: FieldMapper) -> None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        assert uncalibrated.calibrate_auto(blank) is False
        assert not uncalibrated.is_calibrated

    def test_with_lines(self, uncalibrated: FieldMapper) -> None:
        """A frame with clear cross-hatched white lines may find intersections."""
        frame = np.zeros((500, 800, 3), dtype=np.uint8)
        frame[:] = (34, 120, 34)  # dark green field
        cv2.line(frame, (50, 100), (750, 100), (255, 255, 255), 3)
        cv2.line(frame, (50, 400), (750, 400), (255, 255, 255), 3)
        cv2.line(frame, (200, 20), (200, 480), (255, 255, 255), 3)
        cv2.line(frame, (600, 20), (600, 480), (255, 255, 255), 3)

        # auto_calibrate will find intersections but return False because
        # it cannot assign field coordinates automatically.
        result = uncalibrated.calibrate_auto(frame)
        assert result is False


# ── Geometry helpers ─────────────────────────────────────────────────

class TestGeometryHelpers:
    def test_line_intersection(self) -> None:
        seg1 = np.array([0, 0, 100, 100])
        seg2 = np.array([100, 0, 0, 100])
        pt = _line_intersection(seg1, seg2)
        assert pt is not None
        assert pt[0] == pytest.approx(50.0)
        assert pt[1] == pytest.approx(50.0)

    def test_parallel_lines_none(self) -> None:
        seg1 = np.array([0, 0, 100, 0])
        seg2 = np.array([0, 50, 100, 50])
        assert _line_intersection(seg1, seg2) is None

    def test_segment_angle_diff_perpendicular(self) -> None:
        seg1 = np.array([0, 0, 100, 0])
        seg2 = np.array([0, 0, 0, 100])
        assert _segment_angle_diff(seg1, seg2) == pytest.approx(90.0, abs=0.1)

    def test_segment_angle_diff_parallel(self) -> None:
        seg1 = np.array([0, 0, 100, 0])
        seg2 = np.array([0, 10, 200, 10])
        assert _segment_angle_diff(seg1, seg2) == pytest.approx(0.0, abs=0.1)

    def test_deduplicate_points(self) -> None:
        pts = [(10.0, 10.0), (11.0, 11.0), (200.0, 200.0)]
        result = _deduplicate_points(pts, min_dist=5.0)
        assert len(result) == 2
