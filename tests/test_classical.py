from __future__ import annotations

import cv2
import numpy as np
import pytest

from lanedet.classical.hough import average_lines
from lanedet.classical.pipeline import LaneDetector, LaneFit, TemporalLaneTracker, process_frame


def make_road(width: int = 640, height: int = 360) -> np.ndarray:
    image = np.full((height, width, 3), 95, dtype=np.uint8)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 4, image.shape).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Two bright, slightly converging lane markings.
    cv2.line(image, (170, 350), (300, 120), (235, 235, 235), 9, cv2.LINE_AA)
    cv2.line(image, (470, 350), (340, 120), (235, 235, 235), 9, cv2.LINE_AA)
    return image


def classical_config() -> dict:
    return {
        "preprocessing": {
            "gaussian_blur": {"kernel_size": [5, 5], "sigma": 0},
            "clahe": {"enabled": False},
        },
        "canny": {"auto": True, "auto_low_scale": 0.5, "auto_high_scale": 1.2},
        "roi": {
            "bottom_left": [0.00, 1.00],
            "top_left": [0.20, 0.25],
            "top_right": [0.80, 0.25],
            "bottom_right": [1.00, 1.00],
        },
        "color_filter": {"enabled": False},
        "hough": {
            "rho": 1,
            "theta_deg": 0.5,
            "threshold": 15,
            "min_line_length": 20,
            "max_line_gap": 60,
            "min_dy": 10,
            "min_abs_slope": 0.10,
            "max_abs_slope": 3.0,
        },
        "lane_fit": {
            "degree": 1,
            "min_segments": 1,
            "min_y_span": 30,
            "y_padding": 10,
            "inlier_residual_px": 20,
            "center_margin_ratio": 0.9,
        },
    }


def test_detector_finds_two_synthetic_lanes():
    image = make_road()
    detection = LaneDetector(classical_config()).detect(image)
    assert detection.left is not None
    assert detection.right is not None
    x_left = float(detection.left.x_at(350))
    x_right = float(detection.right.x_at(350))
    assert x_left < x_right
    assert 120 < x_left < 260
    assert 380 < x_right < 520
    assert detection.lane_width_px is not None
    assert detection.lane_width_px > 100


def test_process_frame_returns_legacy_tuples():
    image = make_road()
    left, right = process_frame(image, config=classical_config())
    assert left is not None and right is not None
    assert len(left) == 4 and len(right) == 4
    assert left[1] >= left[3]  # bottom y first, top y second
    assert right[1] >= right[3]


def test_detector_rejects_bad_input():
    with pytest.raises(ValueError):
        LaneDetector(classical_config()).detect(None)
    with pytest.raises(ValueError):
        LaneDetector(classical_config()).detect(np.zeros((10, 10), dtype=np.uint8))


def _fit(side: str, x_at_bottom: float) -> LaneFit:
    # Constant x: easy to reason about in tracking tests.
    return LaneFit(
        coeffs=np.asarray([0.0, x_at_bottom]),
        side=side,
        y_min=100.0,
        y_max=350.0,
        confidence=0.8,
        inliers=10,
        support=5000.0,
    )


def test_temporal_tracker_smooths_coefficients():
    from lanedet.classical.pipeline import LaneDetection

    tracker = TemporalLaneTracker(alpha=0.5)
    first = LaneDetection(_fit("left", 200), _fit("right", 400), frame_width=640, frame_height=360)
    tracker.update(first)
    second = LaneDetection(_fit("left", 300), _fit("right", 500), frame_width=640, frame_height=360)
    smoothed = tracker.update(second)
    assert smoothed.left is not None
    assert float(smoothed.left.x_at(300)) == pytest.approx(250.0)
    assert float(smoothed.right.x_at(300)) == pytest.approx(450.0)


def test_temporal_tracker_holds_last_lane_through_dropouts():
    from lanedet.classical.pipeline import LaneDetection

    tracker = TemporalLaneTracker(alpha=1.0, max_missing=2)
    tracker.update(LaneDetection(_fit("left", 200), _fit("right", 400), frame_width=640, frame_height=360))
    held = tracker.update(LaneDetection(None, None, frame_width=640, frame_height=360))
    assert held.left is not None
    assert held.right is not None
    # Exceeding max_missing resets the state.
    tracker.update(LaneDetection(None, None, frame_width=640, frame_height=360))
    tracker.update(LaneDetection(None, None, frame_width=640, frame_height=360))
    assert tracker.left is None


def test_average_lines_legacy_helper():
    lines = np.asarray(
        [
            [[100, 350, 300, 120]],
            [[110, 350, 310, 120]],
            [[480, 350, 340, 120]],
        ]
    )
    left, right = average_lines(lines, (360, 640, 3), {"y_min_ratio": 0.3, "y_max_ratio": 1.0})
    assert left is not None and right is not None
    assert left[1] == 360 and left[3] == 108
    assert right[0] > left[0]
