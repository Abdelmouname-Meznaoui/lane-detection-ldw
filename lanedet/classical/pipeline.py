"""Classical Canny/Hough lane detector with robust line fitting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import load_config, roi_vertices


@dataclass
class Segment:
    """A Hough line segment expressed as ``x(y)``."""

    x1: float
    y1: float
    x2: float
    y2: float
    length: float
    dxdy: float

    def x_at(self, y: float) -> float:
        return self.x1 + self.dxdy * (y - self.y1)

    @property
    def y_min(self) -> float:
        return min(self.y1, self.y2)

    @property
    def y_max(self) -> float:
        return max(self.y1, self.y2)


@dataclass
class LaneFit:
    """A lane boundary model ``x = polyval(coeffs, y)``."""

    coeffs: np.ndarray
    side: str
    y_min: float
    y_max: float
    confidence: float
    inliers: int
    support: float

    def x_at(self, y: float | np.ndarray) -> np.ndarray:
        return np.polyval(self.coeffs, y)

    def points(self, step: int = 10) -> np.ndarray:
        rows = np.arange(int(self.y_min), int(self.y_max) + 1, step, dtype=np.float64)
        if rows.size < 2:
            rows = np.asarray([self.y_min, self.y_max], dtype=np.float64)
        xs = np.asarray(self.x_at(rows), dtype=np.float64)
        return np.column_stack([xs, rows])

    def to_segment(self) -> tuple[int, int, int, int]:
        """Return ``(x_bottom, y_bottom, x_top, y_top)`` for legacy callers."""
        y_bottom, y_top = int(round(self.y_max)), int(round(self.y_min))
        return (
            int(round(float(self.x_at(y_bottom)))),
            y_bottom,
            int(round(float(self.x_at(y_top)))),
            y_top,
        )


@dataclass
class LaneDetection:
    """Result of one classical detection pass."""

    left: LaneFit | None
    right: LaneFit | None
    segments: list[Segment] = field(default_factory=list)
    edges: np.ndarray | None = None
    frame_width: int = 0
    frame_height: int = 0

    @property
    def lane_width_px(self) -> float | None:
        if self.left is None or self.right is None:
            return None
        y = self.frame_height * 0.95
        width = float(self.right.x_at(y) - self.left.x_at(y))
        return width if width > 0 else None

    @property
    def center_offset_px(self) -> float | None:
        """Ego centre minus lane centre at the bottom of the frame.

        Negative means the vehicle sits left of the lane centre, positive means
        right of it.
        """
        width = self.lane_width_px
        if width is None:
            return None
        y = self.frame_height * 0.95
        lane_center = float((self.left.x_at(y) + self.right.x_at(y)) / 2.0)
        return float(self.frame_width / 2.0 - lane_center)

    @property
    def center_offset_ratio(self) -> float | None:
        width = self.lane_width_px
        offset = self.center_offset_px
        if width is None or offset is None or width == 0:
            return None
        return float(offset / width)


class LaneDetector:
    """Detect the two ego-lane boundaries in a single image."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(config or {})
        self.roi_override: np.ndarray | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> LaneDetector:
        return cls(load_config(path))

    def set_roi(self, polygon: np.ndarray | None) -> None:
        self.roi_override = None if polygon is None else np.asarray(polygon, dtype=np.int32)

    def detect(self, frame: np.ndarray) -> LaneDetection:
        if frame is None:
            raise ValueError("frame must be a loaded BGR image")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"frame must be HxWx3 BGR, got {frame.shape}")

        height, width = frame.shape[:2]
        edges = self._edge_image(frame)
        segments = self._hough_segments(edges)
        left = self._fit_side(segments, "left", width, height)
        right = self._fit_side(segments, "right", width, height)
        left, right = self._reconcile(left, right, width, height)
        return LaneDetection(
            left=left,
            right=right,
            segments=segments,
            edges=edges,
            frame_width=width,
            frame_height=height,
        )

    # ------------------------------------------------------------------
    # Image processing
    # ------------------------------------------------------------------
    def _roi_polygon(self, shape: Sequence[int]) -> np.ndarray:
        if self.roi_override is not None:
            return self.roi_override
        roi_config = self.config.get("roi")
        if roi_config is None:
            height, width = int(shape[0]), int(shape[1])
            return np.asarray(
                [[[(0, height), (int(0.4 * width), int(0.4 * height)), (int(0.7 * width), int(0.4 * height)), (width, height)]]],
                dtype=np.int32,
            )
        return roi_vertices(shape, roi_config)

    def _edge_image(self, frame: np.ndarray) -> np.ndarray:
        preprocessing = self.config.get("preprocessing", {})
        canny_config = self.config.get("canny", {})

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kernel = tuple(preprocessing.get("gaussian_blur", {}).get("kernel_size", (5, 5)))
        sigma = preprocessing.get("gaussian_blur", {}).get("sigma", 0)
        blurred = cv2.GaussianBlur(gray, kernel, sigma)

        clahe_config = preprocessing.get("clahe", {})
        if clahe_config.get("enabled", True):
            clahe = cv2.createCLAHE(
                clipLimit=float(clahe_config.get("clip_limit", 2.0)),
                tileGridSize=tuple(clahe_config.get("tile_grid_size", (8, 8))),
            )
            equalized = clahe.apply(blurred)
        else:
            equalized = blurred

        if canny_config.get("auto", True):
            median = float(np.median(equalized))
            low = int(max(10, min(255, canny_config.get("auto_low_scale", 0.55) * median)))
            high = int(max(low + 20, min(255, canny_config.get("auto_high_scale", 1.35) * median)))
        else:
            low = int(canny_config.get("threshold1", 50))
            high = int(canny_config.get("threshold2", 150))

        edges = cv2.Canny(equalized, low, high)
        polygon = self._roi_polygon(frame.shape)
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, polygon, 255)
        edges = cv2.bitwise_and(edges, mask)

        color_config = self.config.get("color_filter", {})
        if color_config.get("enabled", True):
            paint = self._paint_mask(gray, color_config)
            edges = cv2.bitwise_and(edges, paint)
        return edges

    @staticmethod
    def _paint_mask(gray: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
        """Keep bright pixels that also stand out from their local background."""
        local_sigma = float(config.get("local_background_sigma", 15))
        local = cv2.GaussianBlur(gray, (0, 0), local_sigma)
        contrast = cv2.subtract(gray, local)
        bright = gray >= int(config.get("min_lightness", 150))
        contrasted = contrast >= int(config.get("min_contrast", 12))
        mask = (bright & contrasted).astype(np.uint8) * 255
        kernel_size = int(config.get("dilate_kernel", 5))
        if kernel_size > 0:
            mask = cv2.dilate(mask, np.ones((kernel_size, kernel_size), np.uint8), iterations=1)
        return mask

    def _hough_segments(self, edges: np.ndarray) -> list[Segment]:
        hough = self.config.get("hough", {})
        lines = cv2.HoughLinesP(
            edges,
            rho=float(hough.get("rho", 1)),
            theta=np.deg2rad(float(hough.get("theta_deg", 0.5))),
            threshold=int(hough.get("threshold", 22)),
            minLineLength=int(hough.get("min_line_length", 20)),
            maxLineGap=int(hough.get("max_line_gap", 90)),
        )
        if lines is None:
            return []

        min_dy = float(hough.get("min_dy", 12))
        min_abs_slope = float(hough.get("min_abs_slope", 0.12))
        max_abs_slope = float(hough.get("max_abs_slope", 3.0))
        segments: list[Segment] = []
        for raw in lines:
            x1, y1, x2, y2 = (float(value) for value in np.asarray(raw).reshape(-1)[:4])
            if abs(y2 - y1) < min_dy:
                continue
            dxdy = (x2 - x1) / (y2 - y1)
            if abs(dxdy) < min_abs_slope or abs(dxdy) > max_abs_slope:
                continue
            length = float(np.hypot(x2 - x1, y2 - y1))
            segments.append(Segment(x1, y1, x2, y2, length, dxdy))
        return segments

    # ------------------------------------------------------------------
    # Robust fitting
    # ------------------------------------------------------------------
    def _fit_side(self, segments: Sequence[Segment], side: str, width: int, height: int) -> LaneFit | None:
        lane_fit = self.config.get("lane_fit", {})
        side_segments = [
            segment for segment in segments if (segment.dxdy < 0 if side == "left" else segment.dxdy > 0)
        ]
        min_segments = int(lane_fit.get("min_segments", 2))
        if len(side_segments) < min_segments:
            return None

        ys: list[float] = []
        xs: list[float] = []
        weights: list[float] = []
        for segment in side_segments:
            ys.extend([segment.y1, segment.y2])
            xs.extend([segment.x1, segment.x2])
            weights.extend([segment.length, segment.length])
        ys_array = np.asarray(ys, dtype=np.float64)
        xs_array = np.asarray(xs, dtype=np.float64)
        weights_array = np.asarray(weights, dtype=np.float64)

        degree = int(lane_fit.get("degree", 1))
        if degree > 1 and len(side_segments) < int(lane_fit.get("quadratic_min_segments", 8)):
            degree = 1

        inlier_mask = np.ones(ys_array.shape, dtype=bool)
        coeffs: np.ndarray | None = None
        residual_limit = float(lane_fit.get("inlier_residual_px", 14))
        iterations = int(lane_fit.get("robust_iterations", 4))
        for _ in range(iterations):
            if int(inlier_mask.sum()) < degree + 1:
                break
            coeffs = np.polyfit(
                ys_array[inlier_mask],
                xs_array[inlier_mask],
                degree,
                w=weights_array[inlier_mask],
            )
            residuals = np.abs(np.polyval(coeffs, ys_array) - xs_array)
            median = float(np.median(residuals[inlier_mask])) + 1e-6
            inlier_mask = residuals <= max(residual_limit, 3.0 * median)

        if coeffs is None or int(inlier_mask.sum()) < degree + 1:
            return None

        inliers = int(inlier_mask.sum())
        support = float(weights_array[inlier_mask].sum())
        if inliers < max(2, min_segments):
            return None

        y_min = float(np.min(ys_array[inlier_mask]))
        y_max = float(np.max(ys_array[inlier_mask]))
        padding = float(lane_fit.get("y_padding", 20))
        y_min = max(0.0, y_min - padding)
        y_max = min(float(height - 1), y_max + padding)
        if y_max - y_min < float(lane_fit.get("min_y_span", 40)):
            return None

        if degree == 2:
            curvature = abs(float(coeffs[0])) * height * height
            if curvature > float(lane_fit.get("max_curvature_px", 2.5 * width)):
                return None

        x_bottom = float(np.polyval(coeffs, height))
        x_top = float(np.polyval(coeffs, 0.42 * height))
        x_mid = float(np.polyval(coeffs, 0.70 * height))
        margin = float(lane_fit.get("x_margin_ratio", 0.25)) * width
        if not (-margin <= x_bottom <= width + margin and -margin <= x_top <= width + margin):
            return None
        if side == "left" and not x_bottom < x_top:
            return None
        if side == "right" and not x_bottom > x_top:
            return None
        center_margin = float(lane_fit.get("center_margin_ratio", 0.12)) * width
        if side == "left" and x_mid > width / 2.0 + center_margin:
            return None
        if side == "right" and x_mid < width / 2.0 - center_margin:
            return None

        confidence = float(min(1.0, support / float(lane_fit.get("support_scale", 6000.0))))
        return LaneFit(
            coeffs=coeffs,
            side=side,
            y_min=y_min,
            y_max=y_max,
            confidence=confidence,
            inliers=inliers,
            support=support,
        )

    @staticmethod
    def _reconcile(
        left: LaneFit | None,
        right: LaneFit | None,
        width: int,
        height: int,
    ) -> tuple[LaneFit | None, LaneFit | None]:
        if left is None or right is None:
            return left, right
        y = height * 0.95
        left_x = float(left.x_at(y))
        right_x = float(right.x_at(y))
        if left_x >= right_x:
            # A crossed pair is almost always a fitting failure; keep the more
            # confident side rather than drawing an inverted corridor.
            return (left, None) if left.confidence >= right.confidence else (None, right)
        lane_width = right_x - left_x
        if lane_width < width * 0.08 or lane_width > width * 1.25:
            return (left, None) if left.confidence >= right.confidence else (None, right)
        return left, right


class TemporalLaneTracker:
    """Exponential smoothing that keeps the last good lane through dropouts."""

    def __init__(self, alpha: float = 0.65, max_missing: int = 8) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.max_missing = int(max_missing)
        self.left: LaneFit | None = None
        self.right: LaneFit | None = None
        self.missing = 0

    def reset(self) -> None:
        self.left = None
        self.right = None
        self.missing = 0

    def update(self, detection: LaneDetection) -> LaneDetection:
        missing_both = detection.left is None and detection.right is None
        self.left, _ = self._smooth(self.left, detection.left)
        self.right, _ = self._smooth(self.right, detection.right)
        self.missing = self.missing + 1 if missing_both else 0
        if self.missing > self.max_missing:
            self.reset()
            return detection
        detection.left = self.left
        detection.right = self.right
        return detection

    def _smooth(self, previous: LaneFit | None, current: LaneFit | None) -> tuple[LaneFit | None, int]:
        if current is not None and previous is not None:
            degree = max(len(previous.coeffs), len(current.coeffs)) - 1
            previous_coeffs = np.pad(previous.coeffs, (degree + 1 - len(previous.coeffs), 0))
            current_coeffs = np.pad(current.coeffs, (degree + 1 - len(current.coeffs), 0))
            coeffs = self.alpha * current_coeffs + (1.0 - self.alpha) * previous_coeffs
            blended = LaneFit(
                coeffs=coeffs,
                side=current.side,
                y_min=min(previous.y_min, current.y_min),
                y_max=max(previous.y_max, current.y_max),
                confidence=self.alpha * current.confidence + (1.0 - self.alpha) * previous.confidence,
                inliers=current.inliers,
                support=current.support,
            )
            return blended, 0
        if current is not None:
            return current, 0
        if previous is not None:
            decayed = LaneFit(
                coeffs=previous.coeffs,
                side=previous.side,
                y_min=previous.y_min,
                y_max=previous.y_max,
                confidence=previous.confidence * 0.9,
                inliers=previous.inliers,
                support=previous.support,
            )
            return decayed, 1
        return None, 1


def process_frame(
    frame: np.ndarray,
    roi_vertices: np.ndarray | None = None,
    config: Mapping[str, Any] | None = None,
    tracker: TemporalLaneTracker | None = None,
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    """Process one frame and return legacy ``(x1, y1, x2, y2)`` lane tuples."""
    detector = LaneDetector(config)
    if roi_vertices is not None:
        detector.set_roi(roi_vertices)
    detection = detector.detect(frame)
    if tracker is not None:
        detection = tracker.update(detection)
    left = detection.left.to_segment() if detection.left is not None else None
    right = detection.right.to_segment() if detection.right is not None else None
    return left, right
