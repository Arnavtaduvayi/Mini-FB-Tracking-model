"""Unit tests for the video I/O module."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.video_io import VideoReader, VideoWriter


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def sample_video(tmp_path: Path) -> str:
    """Create a tiny 10-frame 64×48 test video."""
    path = str(tmp_path / "test.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 25.0, (64, 48))
    for i in range(10):
        frame = np.full((48, 64, 3), i * 25, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


# ── VideoReader ──────────────────────────────────────────────────────

class TestVideoReader:
    def test_open(self, sample_video: str) -> None:
        reader = VideoReader(sample_video)
        assert reader.fps == pytest.approx(25.0, abs=1.0)
        assert reader.resolution == (64, 48)
        assert reader.frame_count == 10
        reader.release()

    def test_frames_generator(self, sample_video: str) -> None:
        with VideoReader(sample_video) as reader:
            frames = list(reader.frames())
        assert len(frames) == 10
        assert frames[0].shape == (48, 64, 3)

    def test_context_manager(self, sample_video: str) -> None:
        with VideoReader(sample_video) as reader:
            assert reader.fps > 0
        assert reader._cap is None

    def test_invalid_path_raises(self) -> None:
        with pytest.raises(IOError, match="Cannot open"):
            VideoReader("/nonexistent/video.mp4")

    def test_reopen(self, sample_video: str) -> None:
        reader = VideoReader(sample_video)
        first_pass = list(reader.frames())
        reader.open()
        second_pass = list(reader.frames())
        assert len(first_pass) == len(second_pass)
        reader.release()


# ── VideoWriter ──────────────────────────────────────────────────────

class TestVideoWriter:
    def test_write_frames(self, tmp_path: Path) -> None:
        path = str(tmp_path / "out.mp4")
        with VideoWriter(path, 30.0, (64, 48)) as writer:
            for _ in range(5):
                frame = np.zeros((48, 64, 3), dtype=np.uint8)
                writer.write(frame)
            assert writer.frames_written == 5

        assert Path(path).exists()
        assert Path(path).stat().st_size > 0

    def test_lazy_open(self, tmp_path: Path) -> None:
        path = str(tmp_path / "lazy.mp4")
        writer = VideoWriter(path, 25.0, (32, 32))
        assert writer._writer is None
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
        assert writer._writer is not None
        writer.release()

    def test_context_manager(self, tmp_path: Path) -> None:
        path = str(tmp_path / "ctx.mp4")
        with VideoWriter(path, 30.0, (64, 48)) as writer:
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        assert writer._writer is None

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        path = str(tmp_path / "sub" / "dir" / "out.mp4")
        with VideoWriter(path, 30.0, (64, 48)) as writer:
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        assert Path(path).exists()


# ── Round-trip ───────────────────────────────────────────────────────

class TestRoundTrip:
    def test_read_write_read(self, sample_video: str, tmp_path: Path) -> None:
        out_path = str(tmp_path / "copy.mp4")
        with VideoReader(sample_video) as reader:
            with VideoWriter(out_path, reader.fps, reader.resolution) as writer:
                for frame in reader.frames():
                    writer.write(frame)

        with VideoReader(out_path) as reader2:
            frames = list(reader2.frames())
        assert len(frames) == 10
