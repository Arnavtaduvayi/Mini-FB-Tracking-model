"""Homography-based mapping from pixel coordinates to field coordinates.

Two calibration modes:

**MODE 1 — Manual** (recommended): the user supplies 4+ pixel↔yard
point correspondences (via interactive tool or a saved JSON file) and
a homography is computed with ``cv2.findHomography``.

**MODE 2 — Auto field-line detection** (experimental): white field
lines are found with HSV thresholding + Hough transform, intersections
are extracted, and a homography is attempted.  This is fragile and
should always be verified visually.

When no calibration is available every mapping method returns ``None``
so the rest of the pipeline can degrade gracefully.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from config import Config

logger = logging.getLogger(__name__)

_YARDS_PER_MILE = 1760.0
_SECONDS_PER_HOUR = 3600.0


class FieldMapper:
    """Map pixel locations to real-world field coordinates (yards).

    Parameters:
        config: Pipeline configuration — ``field_width_yards``,
                ``field_height_yards``, and ``calibration_path`` are
                read from here.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._homography: np.ndarray | None = None
        self._inv_homography: np.ndarray | None = None
        self._pixel_points: np.ndarray | None = None
        self._field_points: np.ndarray | None = None
        self._pixels_per_yard: float | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_calibrated(self) -> bool:
        return self._homography is not None

    @property
    def pixels_per_yard(self) -> float | None:
        """Average pixels-per-yard ratio (perspective-dependent estimate).

        Useful as a rough scalar for modules that need a single
        conversion factor (e.g. the action classifier).
        """
        return self._pixels_per_yard

    # ------------------------------------------------------------------
    # MODE 1 — Manual calibration
    # ------------------------------------------------------------------

    def calibrate_manual(
        self,
        pixel_points: np.ndarray,
        field_points: np.ndarray,
    ) -> bool:
        """Compute the homography from manual point correspondences.

        Args:
            pixel_points: ``(N, 2)`` pixel coordinates (N ≥ 4).
            field_points: ``(N, 2)`` matching field coordinates in yards.

        Returns:
            ``True`` if the homography was computed successfully.
        """
        pixel_points = np.asarray(pixel_points, dtype=np.float64)
        field_points = np.asarray(field_points, dtype=np.float64)

        if len(pixel_points) < 4 or len(field_points) < 4:
            logger.error("Need ≥ 4 point pairs, got %d.", len(pixel_points))
            return False
        if len(pixel_points) != len(field_points):
            logger.error("Point count mismatch (%d vs %d).",
                         len(pixel_points), len(field_points))
            return False

        H, mask = cv2.findHomography(pixel_points, field_points, cv2.RANSAC, 5.0)
        if H is None:
            logger.error("cv2.findHomography failed — points may be degenerate.")
            return False

        self._homography = H
        self._inv_homography = np.linalg.inv(H)
        self._pixel_points = pixel_points
        self._field_points = field_points
        self._pixels_per_yard = self._estimate_pixels_per_yard()

        inliers = int(mask.sum()) if mask is not None else len(pixel_points)
        logger.info(
            "Homography computed (%d / %d inliers). px/yard ≈ %.1f",
            inliers, len(pixel_points),
            self._pixels_per_yard or 0,
        )
        return True

    # Legacy alias
    compute_homography = calibrate_manual

    # ------------------------------------------------------------------
    # MODE 2 — Auto field-line detection (experimental)
    # ------------------------------------------------------------------

    def calibrate_auto(self, frame: np.ndarray) -> bool:
        """**Experimental.** Detect field lines and derive a homography.

        This uses HSV white-thresholding and probabilistic Hough
        transforms.  It is unreliable under non-ideal lighting or
        camera angles and should always be verified visually.

        Args:
            frame: BGR image of the field.

        Returns:
            ``True`` if at least 4 line intersections were found and the
            homography could be computed.
        """
        logger.warning("Auto-calibration is EXPERIMENTAL — verify results visually.")

        intersections = self._detect_line_intersections(frame)
        if len(intersections) < 4:
            logger.warning(
                "Only %d intersections found (need ≥ 4). Auto-calibration failed.",
                len(intersections),
            )
            return False

        pixel_pts = np.array(intersections[:4], dtype=np.float64)

        logger.warning(
            "Auto-detected 4 candidate pixel points: %s. "
            "You MUST supply the matching field yard coordinates manually "
            "(save them into calibration.json).",
            pixel_pts.tolist(),
        )
        return False

    @staticmethod
    def _detect_line_intersections(frame: np.ndarray) -> list[tuple[float, float]]:
        """Find intersection points of white field lines via Hough transform."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, (0, 0, 200), (180, 50, 255))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        edges = cv2.Canny(white_mask, 50, 150)

        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi / 180, threshold=80,
            minLineLength=60, maxLineGap=15,
        )
        if lines is None or len(lines) < 2:
            return []

        segments = lines[:, 0, :]
        intersections: list[tuple[float, float]] = []
        h, w = frame.shape[:2]

        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                pt = _line_intersection(segments[i], segments[j])
                if pt is not None and 0 <= pt[0] < w and 0 <= pt[1] < h:
                    angle = _segment_angle_diff(segments[i], segments[j])
                    if angle > 30:
                        intersections.append(pt)

        intersections = _deduplicate_points(intersections, min_dist=20)
        return intersections

    # ------------------------------------------------------------------
    # Core mapping
    # ------------------------------------------------------------------

    def map_point(self, px: float, py: float) -> tuple[float, float] | None:
        """Map a single pixel coordinate to field yards.

        Returns:
            ``(yard_x, yard_y)`` or ``None`` if not calibrated.
        """
        if self._homography is None:
            return None
        result = self._transform(np.array([[px, py]], dtype=np.float64),
                                 self._homography)
        return (float(result[0, 0]), float(result[0, 1]))

    def map_points(self, pixel_points: np.ndarray) -> np.ndarray | None:
        """Map an ``(N, 2)`` array of pixel coordinates to field yards.

        Returns:
            ``(N, 2)`` array of yard coordinates, or ``None``.
        """
        if self._homography is None:
            return None
        return self._transform(np.asarray(pixel_points, dtype=np.float64),
                               self._homography)

    def pixel_to_field(self, points: np.ndarray) -> np.ndarray | None:
        """Project pixel coordinates onto the field plane.

        Args:
            points: ``(N, 2)`` pixel coordinates.

        Returns:
            ``(N, 2)`` field coordinates in yards, or ``None``.
        """
        return self.map_points(points)

    def field_to_pixel(self, points: np.ndarray) -> np.ndarray | None:
        """Back-project field coordinates into the pixel domain.

        Args:
            points: ``(N, 2)`` field coordinates in yards.

        Returns:
            ``(N, 2)`` pixel coordinates, or ``None``.
        """
        if self._inv_homography is None:
            return None
        return self._transform(np.asarray(points, dtype=np.float64),
                               self._inv_homography)

    def map_distance(
        self,
        px1: float, py1: float,
        px2: float, py2: float,
    ) -> float | None:
        """Euclidean distance in yards between two pixel locations.

        Returns:
            Distance in yards, or ``None`` if not calibrated.
        """
        a = self.map_point(px1, py1)
        b = self.map_point(px2, py2)
        if a is None or b is None:
            return None
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def map_speed(
        self,
        pixels_per_frame: float,
        fps: float | None = None,
    ) -> float | None:
        """Convert a pixel-domain speed to miles per hour.

        Uses :attr:`pixels_per_yard` as the conversion factor.

        Args:
            pixels_per_frame: Speed in pixels / frame.
            fps:              Frames per second (defaults to
                              ``config.video_fps``).

        Returns:
            Speed in MPH, or ``None`` if not calibrated.
        """
        if self._pixels_per_yard is None or self._pixels_per_yard == 0:
            return None
        if fps is None:
            fps = self.config.video_fps
        yards_per_frame = pixels_per_frame / self._pixels_per_yard
        yards_per_second = yards_per_frame * fps
        return yards_per_second * _SECONDS_PER_HOUR / _YARDS_PER_MILE

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save_calibration(self, path: str | Path | None = None) -> None:
        """Write the current calibration to a JSON file.

        Args:
            path: Output path (defaults to ``config.calibration_path``).
        """
        if self._pixel_points is None or self._field_points is None:
            logger.warning("No calibration data to save.")
            return

        path = Path(path or self.config.calibration_path)
        data = {
            "pixel_points": self._pixel_points.tolist(),
            "field_points": self._field_points.tolist(),
            "homography": self._homography.tolist() if self._homography is not None else None,
            "field_width_yards": self.config.field_width_yards,
            "field_height_yards": self.config.field_height_yards,
            "pixels_per_yard": self._pixels_per_yard,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        path.write_text(json.dumps(data, indent=2))
        logger.info("Calibration saved to %s", path)

    def load_calibration(self, path: str | Path | None = None) -> bool:
        """Load a calibration from a JSON file and recompute the homography.

        Args:
            path: Input path (defaults to ``config.calibration_path``).

        Returns:
            ``True`` if the file was found and calibration succeeded.
        """
        path = Path(path or self.config.calibration_path)
        if not path.exists():
            logger.debug("Calibration file %s not found.", path)
            return False

        try:
            data = json.loads(path.read_text())
            px = np.array(data["pixel_points"], dtype=np.float64)
            fd = np.array(data["field_points"], dtype=np.float64)
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.error("Failed to parse %s: %s", path, exc)
            return False

        logger.info("Loaded calibration from %s (%d points).", path, len(px))
        return self.calibrate_manual(px, fd)

    # ------------------------------------------------------------------
    # Interactive calibration utility
    # ------------------------------------------------------------------

    @staticmethod
    def run_interactive_calibration(
        video_path: str,
        output_json: str = "calibration.json",
        num_points: int = 4,
    ) -> list[tuple[list[float], list[float]]] | None:
        """Open the first frame and let the user click calibration points.

        Requires ``opencv-python`` (not ``-headless``).  The user
        clicks *num_points* pixel locations, then types the matching
        yard coordinates in the terminal.

        Args:
            video_path:  Path to the input video.
            output_json: Where to save the result.
            num_points:  How many points to collect (≥ 4).

        Returns:
            List of ``(pixel, field)`` pairs, or ``None`` on failure.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[calibrate] Cannot open video: {video_path}")
            return None

        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print("[calibrate] Cannot read first frame.")
            return None

        clicked: list[tuple[int, int]] = []

        def _on_click(event, x, y, flags, param):  # type: ignore[no-untyped-def]
            if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < num_points:
                clicked.append((x, y))
                cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
                cv2.putText(frame, str(len(clicked)), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Calibrate — click field landmarks", frame)

        try:
            cv2.imshow("Calibrate — click field landmarks", frame)
            cv2.setMouseCallback("Calibrate — click field landmarks", _on_click)

            print(f"[calibrate] Click {num_points} field landmarks in the window, "
                  "then press any key.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("[calibrate] cv2.imshow unavailable — install opencv-python "
                  "(not headless) for interactive calibration.")
            return None

        if len(clicked) < num_points:
            print(f"[calibrate] Only {len(clicked)} points clicked (need {num_points}).")
            return None

        pixel_pts: list[list[float]] = []
        field_pts: list[list[float]] = []
        for i, (px, py) in enumerate(clicked):
            yard_str = input(
                f"  Point {i + 1} pixel=({px}, {py}) → enter yard coords "
                f"as 'x,y': "
            )
            parts = [float(s.strip()) for s in yard_str.split(",")]
            pixel_pts.append([float(px), float(py)])
            field_pts.append(parts[:2])

        data = {
            "pixel_points": pixel_pts,
            "field_points": field_pts,
            "field_width_yards": 100.0,
            "field_height_yards": 53.3,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        Path(output_json).write_text(json.dumps(data, indent=2))
        print(f"[calibrate] Saved to {output_json}")
        return list(zip(pixel_pts, field_pts))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _transform(points: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Apply a 3×3 homography to an ``(N, 2)`` point array."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, H)
        return transformed.reshape(-1, 2)

    def _estimate_pixels_per_yard(self) -> float | None:
        """Compute average px/yard from calibration point pairs."""
        if self._pixel_points is None or self._field_points is None:
            return None
        if len(self._pixel_points) < 2:
            return None

        ratios: list[float] = []
        n = len(self._pixel_points)
        for i in range(n):
            for j in range(i + 1, n):
                px_dist = float(np.linalg.norm(
                    self._pixel_points[i] - self._pixel_points[j]
                ))
                fd_dist = float(np.linalg.norm(
                    self._field_points[i] - self._field_points[j]
                ))
                if fd_dist > 0.1:
                    ratios.append(px_dist / fd_dist)

        if not ratios:
            return None
        ratios.sort()
        return ratios[len(ratios) // 2]


# ── Module-level geometry helpers ─────────────────────────────────────

def _line_intersection(
    seg1: np.ndarray, seg2: np.ndarray,
) -> tuple[float, float] | None:
    """Intersection of two line segments (extended to infinite lines).

    Each segment is ``[x1, y1, x2, y2]``.  Returns ``None`` when the
    lines are (nearly) parallel.
    """
    x1, y1, x2, y2 = seg1
    x3, y3, x4, y4 = seg2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None

    t_num = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
    t = t_num / denom
    ix = x1 + t * (x2 - x1)
    iy = y1 + t * (y2 - y1)
    return (float(ix), float(iy))


def _segment_angle_diff(seg1: np.ndarray, seg2: np.ndarray) -> float:
    """Unsigned angle in degrees between two line-segment directions."""
    d1 = np.array([seg1[2] - seg1[0], seg1[3] - seg1[1]], dtype=np.float64)
    d2 = np.array([seg2[2] - seg2[0], seg2[3] - seg2[1]], dtype=np.float64)
    m1, m2 = np.linalg.norm(d1), np.linalg.norm(d2)
    if m1 < 1e-9 or m2 < 1e-9:
        return 0.0
    cos_a = np.clip(np.dot(d1, d2) / (m1 * m2), -1.0, 1.0)
    return float(np.degrees(np.arccos(abs(cos_a))))


def _deduplicate_points(
    pts: list[tuple[float, float]], min_dist: float = 20.0,
) -> list[tuple[float, float]]:
    """Remove near-duplicate points."""
    unique: list[tuple[float, float]] = []
    for p in pts:
        if all(math.hypot(p[0] - u[0], p[1] - u[1]) >= min_dist for u in unique):
            unique.append(p)
    return unique
