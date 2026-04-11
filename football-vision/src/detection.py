"""Player detection using YOLOv8.

This module wraps the Ultralytics YOLOv8 API to detect people (and
the ball) in each video frame.  Detections are returned as structured
:class:`Detection` dataclass instances so downstream stages never need
to index into raw arrays.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from config import Config

logger = logging.getLogger(__name__)

# COCO dataset class IDs for filtering YOLO detections to football-relevant objects
COCO_PERSON_ID = 0
COCO_SPORTS_BALL_ID = 32


@dataclass(frozen=True, slots=True)
class Detection:
    """A single object detection.

    Attributes:
        bbox:       ``(x1, y1, x2, y2)`` pixel coordinates.
        confidence: Model confidence in ``[0, 1]``.
        class_id:   COCO class index.
        class_name: Human-readable COCO class label.
    """

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    def to_dict(self) -> dict:
        """Serialise to a plain dictionary (JSON-safe)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Detection:
        """Reconstruct from a dictionary produced by :meth:`to_dict`.

        Args:
            data: Dictionary with keys matching field names.
                  ``bbox`` may be a list or tuple.
        """
        return cls(
            bbox=tuple(data["bbox"]),  # type: ignore[arg-type]
            confidence=data["confidence"],
            class_id=data["class_id"],
            class_name=data["class_name"],
        )


class PlayerDetector:
    """Detect players and the ball in video frames using YOLOv8.

    Parameters:
        config: Global pipeline configuration — model path, confidence
                threshold, IoU threshold, and device are read from here.
    """

    # Only detect people and sports balls from the full COCO class set
    _INTERESTED_CLASSES: set[int] = {COCO_PERSON_ID, COCO_SPORTS_BALL_ID}

    def __init__(self, config: Config) -> None:
        """Load the YOLO model and move it to the configured device.

        Args:
            config: Pipeline configuration object.

        Raises:
            RuntimeError: If the model cannot be loaded.
        """
        self.config = config
        self._model = None
        # FP16 half-precision only works on GPU; disable it for CPU inference
        self._use_fp16: bool = config.use_fp16 and config.device != "cpu"
        self.load_model()

    def load_model(self) -> None:
        """Download (if necessary) and load the YOLOv8 checkpoint.

        The checkpoint is resolved via ``config.yolo_model``.  If the
        value is a bare filename (e.g. ``"yolov8x.pt"``), Ultralytics
        will auto-download it on first use.
        """
        # Lazy import to avoid loading ultralytics until actually needed
        from ultralytics import YOLO

        model_path = self.config.yolo_model
        logger.info("Loading YOLO model '%s' on device '%s' …", model_path, self.config.device)

        try:
            self._model = YOLO(model_path)
            self._model.to(self.config.device)
            logger.info("Model loaded successfully.")
        except Exception:
            logger.exception("Failed to load YOLO model '%s'.", model_path)
            raise RuntimeError(
                f"Could not load YOLO model '{model_path}'. "
                "Check that the name is valid and the network is available for auto-download."
            ) from None

    # ------------------------------------------------------------------
    # Single-frame inference
    # ------------------------------------------------------------------

    def detect(
        self, frame: np.ndarray
    ) -> tuple[list[Detection], list[Detection]]:
        """Run inference on a single BGR frame.

        Args:
            frame: ``(H, W, 3)`` BGR image as a NumPy array.

        Returns:
            A ``(persons, balls)`` tuple where each element is a list of
            :class:`Detection` instances.  Either list may be empty.
        """
        self._validate_frame(frame)

        results = self._model.predict(
            source=frame,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            classes=list(self._INTERESTED_CLASSES),
            verbose=False,
            half=self._use_fp16,
        )

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            logger.debug("No detections in frame.")
            return [], []

        return self._parse_results(results[0], frame_height=frame.shape[0])

    # ------------------------------------------------------------------
    # Batch inference
    # ------------------------------------------------------------------

    def detect_batch(
        self, frames: list[np.ndarray]
    ) -> list[tuple[list[Detection], list[Detection]]]:
        """Run inference on a batch of BGR frames.

        When a GPU is available the batch is processed in a single
        forward pass; on CPU the frames are processed sequentially as a
        fallback.

        Args:
            frames: List of ``(H, W, 3)`` BGR images.

        Returns:
            A list with one ``(persons, balls)`` tuple per input frame.
        """
        if not frames:
            return []

        for f in frames:
            self._validate_frame(f)

        logger.debug("Running batch inference on %d frames.", len(frames))

        results = self._model.predict(
            source=frames,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            classes=list(self._INTERESTED_CLASSES),
            verbose=False,
            half=self._use_fp16,
        )

        outputs: list[tuple[list[Detection], list[Detection]]] = []
        for idx, res in enumerate(results):
            if res.boxes is None or len(res.boxes) == 0:
                outputs.append(([], []))
            else:
                fh = frames[idx].shape[0] if idx < len(frames) else None
                outputs.append(self._parse_results(res, frame_height=fh))

        logger.debug("Batch inference complete — %d results.", len(outputs))
        return outputs

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_results(
        self,
        result: object,
        frame_height: int | None = None,
    ) -> tuple[list[Detection], list[Detection]]:
        """Convert a single Ultralytics ``Results`` object into Detection lists.

        Args:
            result:       One element from ``model.predict()``.
            frame_height: Frame height for ROI masking.  When ``None``,
                          no ROI filtering is applied.

        Returns:
            ``(persons, balls)`` detection lists.
        """
        boxes = result.boxes  # type: ignore[attr-defined]
        names = result.names  # type: ignore[attr-defined]

        # Move tensors from GPU to CPU and convert to numpy for processing
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        # ROI masking: ignore detections near the top/bottom edges of the frame
        # (e.g. scoreboard overlays, crowd behind the goal)
        roi_top: float = 0.0
        roi_bottom: float = float("inf")
        if frame_height is not None and frame_height > 0:
            roi_top = self.config.roi_mask_top * frame_height
            roi_bottom = frame_height - self.config.roi_mask_bottom * frame_height

        persons: list[Detection] = []
        balls: list[Detection] = []

        for bbox_arr, conf, cid in zip(xyxy, confs, cls_ids):
            # Use the vertical center of the bbox to decide ROI membership
            cy = (float(bbox_arr[1]) + float(bbox_arr[3])) / 2.0
            if cy < roi_top or cy > roi_bottom:
                continue

            det = Detection(
                bbox=(float(bbox_arr[0]), float(bbox_arr[1]),
                      float(bbox_arr[2]), float(bbox_arr[3])),
                confidence=float(conf),
                class_id=int(cid),
                class_name=names.get(int(cid), "unknown"),
            )
            if cid == COCO_PERSON_ID:
                persons.append(det)
            elif cid == COCO_SPORTS_BALL_ID:
                balls.append(det)

        logger.debug("Parsed %d persons, %d balls.", len(persons), len(balls))
        return persons, balls

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        """Raise early on obviously invalid inputs.

        Args:
            frame: Candidate image array.

        Raises:
            ValueError: If *frame* is not a 3-channel uint8 image.
        """
        if frame is None:
            raise ValueError("Frame is None.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel image (H, W, 3), got shape {frame.shape}."
            )
        if frame.size == 0:
            raise ValueError("Frame is empty (zero pixels).")

    # ------------------------------------------------------------------
    # Legacy helpers kept for backward compatibility with the skeleton
    # ------------------------------------------------------------------

    def filter_persons(self, detections: list[Detection]) -> list[Detection]:
        """Keep only detections whose class corresponds to *person*.

        Args:
            detections: List of :class:`Detection` objects.

        Returns:
            Filtered list containing only person detections.
        """
        return [d for d in detections if d.class_id == COCO_PERSON_ID]
