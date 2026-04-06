"""Unit tests for the player detection module."""

from __future__ import annotations

import numpy as np
import pytest

from config import Config
from src.detection import Detection, PlayerDetector, COCO_PERSON_ID, COCO_SPORTS_BALL_ID


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def config() -> Config:
    """Config that uses the tiny model and forces CPU."""
    return Config(device="cpu", yolo_model="yolov8n.pt")


@pytest.fixture(scope="module")
def detector(config: Config) -> PlayerDetector:
    """A fully-initialised PlayerDetector (model downloaded once per suite)."""
    return PlayerDetector(config)


# ── Detection dataclass ──────────────────────────────────────────────

class TestDetectionDataclass:
    """Verify the Detection value object."""

    def test_fields(self) -> None:
        det = Detection(
            bbox=(10.0, 20.0, 100.0, 200.0),
            confidence=0.92,
            class_id=0,
            class_name="person",
        )
        assert det.bbox == (10.0, 20.0, 100.0, 200.0)
        assert det.confidence == 0.92
        assert det.class_id == 0
        assert det.class_name == "person"

    def test_immutability(self) -> None:
        det = Detection(bbox=(0, 0, 1, 1), confidence=0.5, class_id=0, class_name="person")
        with pytest.raises(AttributeError):
            det.confidence = 0.99  # type: ignore[misc]

    def test_to_dict(self) -> None:
        det = Detection(
            bbox=(1.0, 2.0, 3.0, 4.0),
            confidence=0.75,
            class_id=32,
            class_name="sports ball",
        )
        d = det.to_dict()
        assert isinstance(d, dict)
        assert d["bbox"] == (1.0, 2.0, 3.0, 4.0)
        assert d["confidence"] == 0.75
        assert d["class_id"] == 32
        assert d["class_name"] == "sports ball"

    def test_from_dict_roundtrip(self) -> None:
        original = Detection(
            bbox=(5.5, 6.5, 7.5, 8.5),
            confidence=0.88,
            class_id=0,
            class_name="person",
        )
        rebuilt = Detection.from_dict(original.to_dict())
        assert rebuilt == original

    def test_from_dict_accepts_list_bbox(self) -> None:
        """JSON deserialisation turns tuples into lists — from_dict should cope."""
        data = {
            "bbox": [1.0, 2.0, 3.0, 4.0],
            "confidence": 0.6,
            "class_id": 0,
            "class_name": "person",
        }
        det = Detection.from_dict(data)
        assert isinstance(det.bbox, tuple)


# ── Model loading ────────────────────────────────────────────────────

class TestModelLoading:
    """Verify that the YOLO model loads correctly."""

    def test_model_loads(self, detector: PlayerDetector) -> None:
        assert detector._model is not None

    def test_config_stored(self, detector: PlayerDetector, config: Config) -> None:
        assert detector.config is config

    def test_invalid_model_raises(self) -> None:
        bad_cfg = Config(device="cpu", yolo_model="nonexistent_model_xyz.pt")
        with pytest.raises(RuntimeError, match="Could not load YOLO model"):
            PlayerDetector(bad_cfg)


# ── Inference ────────────────────────────────────────────────────────

class TestInference:
    """Test single-frame and batch detection."""

    def test_blank_image_returns_few_detections(self, detector: PlayerDetector) -> None:
        """A solid-white image should produce zero or very few false positives."""
        white = np.full((640, 640, 3), 255, dtype=np.uint8)
        persons, balls = detector.detect(white)
        assert len(persons) <= 2
        assert len(balls) <= 2

    def test_black_image_returns_few_detections(self, detector: PlayerDetector) -> None:
        black = np.zeros((640, 640, 3), dtype=np.uint8)
        persons, balls = detector.detect(black)
        assert len(persons) <= 2
        assert len(balls) <= 2

    def test_return_types(self, detector: PlayerDetector) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        persons, balls = detector.detect(frame)
        assert isinstance(persons, list)
        assert isinstance(balls, list)
        for det in persons:
            assert isinstance(det, Detection)
            assert det.class_id == COCO_PERSON_ID
        for det in balls:
            assert isinstance(det, Detection)
            assert det.class_id == COCO_SPORTS_BALL_ID

    def test_detect_batch_empty(self, detector: PlayerDetector) -> None:
        assert detector.detect_batch([]) == []

    def test_detect_batch_multiple(self, detector: PlayerDetector) -> None:
        frames = [np.zeros((320, 320, 3), dtype=np.uint8) for _ in range(3)]
        results = detector.detect_batch(frames)
        assert len(results) == 3
        for persons, balls in results:
            assert isinstance(persons, list)
            assert isinstance(balls, list)


# ── Edge cases / validation ──────────────────────────────────────────

class TestValidation:
    """Verify that bad inputs are caught early."""

    def test_none_frame_raises(self, detector: PlayerDetector) -> None:
        with pytest.raises(ValueError, match="None"):
            detector.detect(None)  # type: ignore[arg-type]

    def test_wrong_dims_raises(self, detector: PlayerDetector) -> None:
        grey = np.zeros((100, 100), dtype=np.uint8)
        with pytest.raises(ValueError, match="3-channel"):
            detector.detect(grey)

    def test_empty_frame_raises(self, detector: PlayerDetector) -> None:
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="empty"):
            detector.detect(empty)


# ── filter_persons helper ────────────────────────────────────────────

class TestFilterPersons:
    def test_filters_correctly(self, detector: PlayerDetector) -> None:
        mixed = [
            Detection(bbox=(0, 0, 1, 1), confidence=0.9, class_id=COCO_PERSON_ID, class_name="person"),
            Detection(bbox=(2, 2, 3, 3), confidence=0.8, class_id=COCO_SPORTS_BALL_ID, class_name="sports ball"),
            Detection(bbox=(4, 4, 5, 5), confidence=0.7, class_id=COCO_PERSON_ID, class_name="person"),
        ]
        result = detector.filter_persons(mixed)
        assert len(result) == 2
        assert all(d.class_id == COCO_PERSON_ID for d in result)
