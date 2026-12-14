"""Uniform (unweighted) line averaging kept for backwards compatibility."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def average_lines(
    lines: Iterable[Sequence[float]] | None,
    frame_shape: Sequence[int],
    lane_fit_config: dict | None = None,
):
    """Average Hough segments into one left and one right line.

    This is the small helper used by the original notebook. New code should
    use :class:`lanedet.classical.pipeline.LaneDetector`, which fits lanes
    robustly and keeps the observed vertical extent of each lane.
    """
    height = int(frame_shape[0])
    config = lane_fit_config or {}
    min_abs_slope = float(config.get("min_abs_slope", 0.0))
    if lines is None:
        return None, None

    left_fits: list[tuple[float, float]] = []
    right_fits: list[tuple[float, float]] = []
    for raw in lines:
        x1, y1, x2, y2 = (float(value) for value in np.asarray(raw).reshape(-1)[:4])
        if x1 == x2:
            continue
        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if abs(slope) < min_abs_slope:
            continue
        if slope < 0:
            left_fits.append((slope, intercept))
        else:
            right_fits.append((slope, intercept))

    left = make_line(left_fits, height, config) if left_fits else None
    right = make_line(right_fits, height, config) if right_fits else None
    return left, right


def make_line(fits: Sequence[tuple[float, float]], height: int, lane_fit_config: dict | None = None):
    slope, intercept = np.average(np.asarray(fits, dtype=np.float64), axis=0)
    config = lane_fit_config or {}
    y1 = int(height * float(config.get("y_max_ratio", 1.0)))
    y2 = int(height * float(config.get("y_min_ratio", 0.6)))
    if abs(slope) < 1e-9:
        return None
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return (x1, y1, x2, y2)
