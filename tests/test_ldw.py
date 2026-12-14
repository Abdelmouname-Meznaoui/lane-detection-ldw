from __future__ import annotations

import numpy as np
import pytest

from lanedet.classical.pipeline import LaneDetection, LaneFit
from lanedet.ldw import LaneDepartureMonitor


def fit(side: str, x_bottom: float) -> LaneFit:
    return LaneFit(
        coeffs=np.asarray([0.0, x_bottom]),
        side=side,
        y_min=100.0,
        y_max=700.0,
        confidence=1.0,
        inliers=10,
        support=5000.0,
    )


def detection(left_x: float, right_x: float) -> LaneDetection:
    return LaneDetection(
        left=fit("left", left_x),
        right=fit("right", right_x),
        frame_width=1280,
        frame_height=720,
    )


def test_centered_vehicle():
    monitor = LaneDepartureMonitor({"smoothing": 1.0})
    state = monitor.evaluate(detection(240, 1040))
    assert state.status == "centered"
    assert state.direction == "center"
    assert state.offset_ratio == pytest.approx(0.0)


def test_warning_when_right_of_lane_centre():
    monitor = LaneDepartureMonitor({"smoothing": 1.0, "warning_ratio": 0.2, "critical_ratio": 0.4})
    state = monitor.evaluate(detection(440, 1240))
    assert state.status == "warning"
    assert state.direction == "left"  # vehicle centre is left of the lane centre
    assert state.offset_ratio == pytest.approx(-0.25)


def test_critical_departure():
    monitor = LaneDepartureMonitor({"smoothing": 1.0, "warning_ratio": 0.2, "critical_ratio": 0.4})
    state = monitor.evaluate(detection(580, 1380))
    assert state.status == "critical"


def test_unknown_when_one_boundary_is_missing():
    monitor = LaneDepartureMonitor()
    state = monitor.evaluate(LaneDetection(None, fit("right", 900), frame_width=1280, frame_height=720))
    assert state.status == "unknown"
    assert state.label == "LANES LOST"


def test_monitor_smooths_offsets():
    monitor = LaneDepartureMonitor({"smoothing": 0.5, "warning_ratio": 0.1})
    first = monitor.evaluate(detection(240, 1040))
    second = monitor.evaluate(detection(340, 1140))
    assert first.offset_ratio == pytest.approx(0.0)
    # -100 px offset blended with 0 => -50 px => -0.0625 ratio, still centered.
    assert second.offset_ratio == pytest.approx(-0.0625)
    assert second.status == "centered"
