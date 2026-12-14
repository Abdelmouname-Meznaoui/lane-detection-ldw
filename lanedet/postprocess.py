"""Convert segmentation outputs (probabilities or class masks) into lane lines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _rows_from_h_samples(h_samples: Sequence[int], height: int) -> list[int]:
    return [int(y) for y in h_samples if 0 <= int(y) < height]


def probabilities_to_lanes(
    probabilities: np.ndarray,
    h_samples: Sequence[int],
    threshold: float = 0.5,
    centroid_radius: int = 8,
    min_points: int = 5,
) -> list[np.ndarray]:
    """Extract one polyline per lane class from a probability map.

    Parameters
    ----------
    probabilities:
        Array ``(num_lanes, height, width)`` containing per-class scores in
        ``[0, 1]``. The background class, if present, is ignored.
    h_samples:
        Rows at which the TuSimple ground truth is defined.
    threshold:
        Minimum peak probability required to emit a point.
    centroid_radius:
        Half-width of the window used to refine the argmax x coordinate.
    min_points:
        Lanes with fewer valid rows are rejected.
    """
    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.ndim != 3:
        raise ValueError(f"probabilities must be (classes, height, width), got {probs.shape}")
    num_lanes, height, width = probs.shape
    lanes: list[np.ndarray] = []

    for lane_index in range(num_lanes):
        points: list[tuple[float, int]] = []
        for y in _rows_from_h_samples(h_samples, height):
            row = probs[lane_index, y]
            x = int(np.argmax(row))
            confidence = float(row[x])
            if confidence < threshold:
                continue
            low = max(0, x - centroid_radius)
            high = min(width, x + centroid_radius + 1)
            weights = row[low:high]
            if weights.sum() <= 0:
                continue
            xs = np.arange(low, high, dtype=np.float32)
            refined_x = float((weights * xs).sum() / weights.sum())
            points.append((refined_x, y))
        if len(points) >= min_points:
            lanes.append(np.asarray(points, dtype=np.float64))

    return sort_lanes(lanes)


def class_mask_to_lanes(
    mask: np.ndarray,
    h_samples: Sequence[int],
    min_pixels: int = 2,
    min_points: int = 5,
) -> list[np.ndarray]:
    """Extract lane polylines from an integer class mask (``0`` is background)."""
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]
    height, width = array.shape[:2]
    lanes: list[np.ndarray] = []
    for class_id in sorted(int(value) for value in np.unique(array) if int(value) != 0):
        points: list[tuple[float, int]] = []
        for y in _rows_from_h_samples(h_samples, height):
            xs = np.flatnonzero(array[y] == class_id)
            if xs.size >= min_pixels:
                points.append((float(xs.mean()), y))
        if len(points) >= min_points:
            lanes.append(np.asarray(points, dtype=np.float64))
    return sort_lanes(lanes)


def binary_mask_to_lanes(
    mask: np.ndarray,
    h_samples: Sequence[int],
    threshold: int = 127,
    min_pixels: int = 2,
    min_points: int = 5,
) -> list[np.ndarray]:
    """Extract lanes from a binary mask by splitting wide runs.

    A binary mask cannot encode lane identity, so each connected x-run in a row
    becomes a separate observation. This helper is mainly used for debug
    visualisations of the classical edge pipeline, not for evaluation.
    """
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]
    height, width = array.shape[:2]
    observations: list[list[tuple[float, int]]] = []
    for y in _rows_from_h_samples(h_samples, height):
        binary = (array[y] > threshold).astype(np.uint8)
        if binary.sum() == 0:
            continue
        starts = np.flatnonzero(np.diff(np.r_[0, binary]) == 1)
        ends = np.flatnonzero(np.diff(np.r_[binary, 0]) == -1) + 1
        for start, end in zip(starts, ends, strict=False):
            if end - start >= min_pixels:
                observations.append([(float((start + end - 1) / 2.0), y)])

    # Greedy nearest-centre tracking from bottom to top.
    tracks: list[list[tuple[float, int]]] = []
    for row in sorted(observations, key=lambda item: item[0][1], reverse=True):
        x, y = row[0]
        best_index = None
        best_distance = 60.0
        for index, track in enumerate(tracks):
            last_x, last_y = track[-1]
            if last_y - y > 60:
                continue
            distance = abs(last_x - x)
            if distance < best_distance:
                best_distance = distance
                best_index = index
        if best_index is None:
            tracks.append(list(row))
        else:
            tracks[best_index].extend(row)

    lanes = [np.asarray(track, dtype=np.float64) for track in tracks if len(track) >= min_points]
    return sort_lanes(lanes)


def sort_lanes(lanes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Sort lanes left-to-right using the x coordinate of their lowest point."""
    def key(lane: np.ndarray) -> float:
        if lane.size == 0:
            return float("inf")
        lowest = lane[np.argmax(lane[:, 1])]
        return float(lowest[0])

    return sorted((np.asarray(lane) for lane in lanes), key=key)
