"""Evaluation drivers for the classical and deep detectors."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from .classical.pipeline import LaneDetector, LaneFit
from .config import ensure_dir, load_config
from .data import DatasetPaths, ego_lane_indices, load_frame_labels
from .ldw import LaneDepartureMonitor
from .metrics import PointMetrics, score_frame
from .visualize import draw_detection, draw_lane, save_image, side_by_side


def lane_points_at(fit: LaneFit, h_samples: Sequence[int], width: int, margin: float = 0.0) -> np.ndarray:
    """Sample a fitted lane at the TuSimple rows inside its observed span."""
    rows = np.asarray(
        [
            int(y)
            for y in h_samples
            if fit.y_min <= float(y) <= fit.y_max
        ],
        dtype=np.float64,
    )
    if rows.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    xs = np.asarray(fit.x_at(rows), dtype=np.float64)
    valid = (xs >= -margin) & (xs <= width + margin)
    return np.column_stack([xs[valid], rows[valid]])


def evaluate_classical(
    config: dict[str, Any] | str | Path,
    split: str = "test",
    limit: int | None = None,
    tolerance: float = 20.0,
    output_dir: str | Path | None = None,
    save_examples: int = 0,
    ego_only: bool = True,
) -> dict[str, Any]:
    """Evaluate the Canny/Hough detector against labelled TuSimple frames."""
    if isinstance(config, (str, Path)):
        config = load_config(config)
    paths = DatasetPaths.from_config(config)
    frames = load_frame_labels(
        paths.labels_for_split(split),
        paths.images_for_split(split),
        paths.mask_root,
        limit=limit,
        require_images=True,
    )

    detector = LaneDetector(config)
    monitor = LaneDepartureMonitor(config.get("ldw"))
    ego_metrics = PointMetrics()
    all_metrics = PointMetrics()
    latency_ms: list[float] = []
    examples: list[np.ndarray] = []
    output_dir = ensure_dir(output_dir or f"runs/classical_{split}")

    for index, frame in enumerate(tqdm(frames, desc=f"classical {split}")):
        image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        started = time.perf_counter()
        detection = detector.detect(image)
        warning = monitor.evaluate(detection)
        latency_ms.append((time.perf_counter() - started) * 1000.0)

        predicted_lanes = []
        for fit in (detection.left, detection.right):
            if fit is None:
                continue
            points = lane_points_at(fit, frame.h_samples, image.shape[1])
            if len(points) >= 2:
                predicted_lanes.append(points)

        all_metrics = all_metrics + score_frame(predicted_lanes, frame.lanes, tolerance=tolerance)
        left_index, right_index = ego_lane_indices(
            frame.lanes,
            image.shape[1],
            reference_y=0.72 * image.shape[0],
        )
        ego_lanes = [
            frame.lanes[index]
            for index in (left_index, right_index)
            if index is not None
        ]
        ego_metrics = ego_metrics + score_frame(predicted_lanes, ego_lanes, tolerance=tolerance)

        if index < save_examples:
            canvas = draw_detection(image, detection, warning)
            for lane in ego_lanes:
                draw_lane(canvas, lane, (60, 60, 235), 3)
            examples.append(canvas)

    if examples:
        contact = side_by_side(
            examples[:3],
            ["prediction (green) / ego ground truth (red)"] * min(3, len(examples)),
        )
        save_image(contact, output_dir / "examples.jpg")

    metrics = {
        "frames": len(frames),
        "split": split,
        "tolerance_px": tolerance,
        "latency_ms_mean": float(np.mean(latency_ms)) if latency_ms else None,
        "latency_ms_p95": float(np.percentile(latency_ms, 95)) if latency_ms else None,
        "ego": ego_metrics.as_dict(),
        "all_lanes": all_metrics.as_dict(),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics


def evaluate_classical_both(
    config: dict[str, Any] | str | Path,
    split: str = "test",
    limit: int | None = None,
    tolerance: float = 20.0,
    output_dir: str | Path | None = None,
    save_examples: int = 0,
) -> dict[str, Any]:
    """Convenience wrapper kept for readable CLI code."""
    return evaluate_classical(
        config,
        split=split,
        limit=limit,
        tolerance=tolerance,
        output_dir=output_dir,
        save_examples=save_examples,
        ego_only=True,
    )
