"""Unit tests for the appearance descriptor module."""

from __future__ import annotations

import numpy as np
import pytest

from src.appearance import AppearanceModel


# ── Helpers ──────────────────────────────────────────────────────────

def _solid_frame(color_bgr: tuple[int, int, int], h: int = 200, w: int = 100) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = color_bgr
    return frame


def _bbox_full(h: int = 200, w: int = 100) -> tuple[float, float, float, float]:
    return (0.0, 0.0, float(w), float(h))


# ── Descriptor computation ───────────────────────────────────────────

class TestDescriptor:
    def test_descriptor_shape(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((255, 0, 0))
        desc = model.compute_raw_descriptor(frame, _bbox_full())
        assert desc is not None
        assert desc.shape == (512,)

    def test_descriptor_normalised(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((0, 128, 0))
        desc = model.compute_raw_descriptor(frame, _bbox_full())
        assert desc is not None
        assert abs(desc.sum() - 1.0) < 1e-5

    def test_tiny_bbox_returns_none(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((255, 0, 0))
        desc = model.compute_raw_descriptor(frame, (0.0, 0.0, 2.0, 2.0))
        assert desc is None

    def test_same_color_high_similarity(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((0, 0, 255))
        d1 = model.compute_raw_descriptor(frame, _bbox_full())
        d2 = model.compute_raw_descriptor(frame, _bbox_full())
        assert d1 is not None and d2 is not None
        sim = AppearanceModel.cosine_similarity(d1, d2)
        assert sim > 0.99

    def test_different_colors_lower_similarity(self) -> None:
        model = AppearanceModel()
        red = _solid_frame((0, 0, 255))
        blue = _solid_frame((255, 0, 0))
        d_red = model.compute_raw_descriptor(red, _bbox_full())
        d_blue = model.compute_raw_descriptor(blue, _bbox_full())
        assert d_red is not None and d_blue is not None
        sim = AppearanceModel.cosine_similarity(d_red, d_blue)
        assert sim < 0.5


# ── Update and retrieval ─────────────────────────────────────────────

class TestUpdateAndRetrieve:
    def test_update_stores_descriptor(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((0, 200, 0))
        model.update(1, frame, _bbox_full())
        desc = model.get_descriptor(1)
        assert desc is not None
        assert desc.shape == (512,)

    def test_get_descriptor_unknown_id(self) -> None:
        model = AppearanceModel()
        assert model.get_descriptor(999) is None

    def test_multiple_updates_averaged(self) -> None:
        model = AppearanceModel()
        frame_a = _solid_frame((0, 0, 255))
        frame_b = _solid_frame((255, 0, 0))
        model.update(1, frame_a, _bbox_full())
        model.update(1, frame_b, _bbox_full())
        desc = model.get_descriptor(1)
        assert desc is not None
        # Average should be different from either pure descriptor
        d_a = model.compute_raw_descriptor(frame_a, _bbox_full())
        d_b = model.compute_raw_descriptor(frame_b, _bbox_full())
        assert d_a is not None and d_b is not None
        sim_a = AppearanceModel.cosine_similarity(desc, d_a)
        sim_b = AppearanceModel.cosine_similarity(desc, d_b)
        assert sim_a < 1.0 or sim_b < 1.0

    def test_tracked_ids(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((128, 128, 128))
        model.update(10, frame, _bbox_full())
        model.update(20, frame, _bbox_full())
        assert model.tracked_ids == {10, 20}


# ── Similarity methods ───────────────────────────────────────────────

class TestSimilarity:
    def test_similarity_same_track(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((0, 128, 255))
        model.update(1, frame, _bbox_full())
        sim = model.similarity(1, 1)
        assert sim > 0.99

    def test_similarity_unknown_returns_zero(self) -> None:
        model = AppearanceModel()
        assert model.similarity(1, 2) == 0.0

    def test_similarity_to_descriptor(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((0, 128, 255))
        model.update(1, frame, _bbox_full())
        desc = model.compute_raw_descriptor(frame, _bbox_full())
        assert desc is not None
        sim = model.similarity_to_descriptor(1, desc)
        assert sim > 0.99

    def test_similarity_to_descriptor_unknown(self) -> None:
        model = AppearanceModel()
        desc = np.ones(512, dtype=np.float32)
        assert model.similarity_to_descriptor(999, desc) == 0.0


# ── Remove and clear ─────────────────────────────────────────────────

class TestRemoveAndClear:
    def test_remove_single(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((128, 128, 128))
        model.update(1, frame, _bbox_full())
        model.update(2, frame, _bbox_full())
        model.remove(1)
        assert model.get_descriptor(1) is None
        assert model.get_descriptor(2) is not None

    def test_clear_all(self) -> None:
        model = AppearanceModel()
        frame = _solid_frame((128, 128, 128))
        model.update(1, frame, _bbox_full())
        model.update(2, frame, _bbox_full())
        model.clear()
        assert model.tracked_ids == set()

    def test_remove_nonexistent(self) -> None:
        model = AppearanceModel()
        model.remove(999)  # should not raise


# ── Cosine similarity edge cases ─────────────────────────────────────

class TestCosineSimilarity:
    def test_zero_vector(self) -> None:
        z = np.zeros(512, dtype=np.float32)
        n = np.ones(512, dtype=np.float32)
        assert AppearanceModel.cosine_similarity(z, n) == 0.0

    def test_identical_vectors(self) -> None:
        v = np.random.rand(512).astype(np.float32)
        assert abs(AppearanceModel.cosine_similarity(v, v) - 1.0) < 1e-5
