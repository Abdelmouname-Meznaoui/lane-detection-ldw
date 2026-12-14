"""Lane-level and point-level evaluation metrics for TuSimple."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class PointMetrics:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    matched_lanes: int = 0
    ground_truth_lanes: int = 0
    predicted_lanes: int = 0

    def __add__(self, other: PointMetrics) -> PointMetrics:
        return PointMetrics(
            self.true_positives + other.true_positives,
            self.false_positives + other.false_positives,
            self.false_negatives + other.false_negatives,
            self.matched_lanes + other.matched_lanes,
            self.ground_truth_lanes + other.ground_truth_lanes,
            self.predicted_lanes + other.predicted_lanes,
        )

    @property
    def accuracy(self) -> float:
        total = self.true_positives + self.false_negatives
        return self.true_positives / total if total else 0.0

    @property
    def precision(self) -> float:
        total = self.true_positives + self.false_positives
        return self.true_positives / total if total else 0.0

    @property
    def recall(self) -> float:
        total = self.true_positives + self.false_negatives
        return self.true_positives / total if total else 0.0

    @property
    def f1(self) -> float:
        precision, recall = self.precision, self.recall
        return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "tp": self.true_positives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "matched_lanes": self.matched_lanes,
            "gt_lanes": self.ground_truth_lanes,
            "pred_lanes": self.predicted_lanes,
        }


def _lane_lookup(lane: np.ndarray) -> dict[int, float]:
    array = np.asarray(lane, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0:
        return {}
    return {int(round(y)): float(x) for x, y in array}


def lane_distance(predicted: np.ndarray, ground_truth: np.ndarray) -> tuple[float, int]:
    """Mean absolute x error at shared rows and the number of shared rows."""
    pred_lookup = _lane_lookup(predicted)
    gt_lookup = _lane_lookup(ground_truth)
    shared = sorted(set(pred_lookup) & set(gt_lookup))
    if not shared:
        return float("inf"), 0
    errors = [abs(pred_lookup[y] - gt_lookup[y]) for y in shared]
    return float(np.mean(errors)), len(shared)


def match_lanes(
    predicted_lanes: Sequence[np.ndarray],
    ground_truth_lanes: Sequence[np.ndarray],
) -> list[tuple[int, int, float]]:
    """Greedily match predicted lanes to ground-truth lanes.

    Matching is one-to-one and minimises the mean point distance over rows the
    two lanes share. Returns ``(pred_index, gt_index, distance)`` triples.
    """
    candidates: list[tuple[float, int, int, int]] = []
    for pred_index, predicted in enumerate(predicted_lanes):
        for gt_index, ground_truth in enumerate(ground_truth_lanes):
            distance, shared = lane_distance(predicted, ground_truth)
            if shared >= 2 and np.isfinite(distance):
                # Prefer more shared rows when distances tie.
                candidates.append((distance, -shared, pred_index, gt_index))

    candidates.sort(key=lambda item: (item[0], item[1]))
    used_predictions: set[int] = set()
    used_ground_truth: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for distance, _, pred_index, gt_index in candidates:
        if pred_index in used_predictions or gt_index in used_ground_truth:
            continue
        used_predictions.add(pred_index)
        used_ground_truth.add(gt_index)
        matches.append((pred_index, gt_index, distance))
    return matches


def score_frame(
    predicted_lanes: Sequence[np.ndarray],
    ground_truth_lanes: Sequence[np.ndarray],
    tolerance: float = 20.0,
) -> PointMetrics:
    """Compute lane-matched point precision/recall for one frame.

    A point counts as correct only against its matched lane, which mirrors the
    TuSimple benchmark's lane-wise accuracy instead of globally nearest points.
    """
    metrics = PointMetrics(
        ground_truth_lanes=len(ground_truth_lanes),
        predicted_lanes=len(predicted_lanes),
    )
    if not predicted_lanes or not ground_truth_lanes:
        metrics.false_negatives = sum(len(lane) for lane in ground_truth_lanes)
        metrics.false_positives = sum(len(lane) for lane in predicted_lanes)
        return metrics

    matches = match_lanes(predicted_lanes, ground_truth_lanes)
    matched_pred = {pred for pred, _, _ in matches}
    matched_gt = {gt for _, gt, _ in matches}

    for pred_index, gt_index, _ in matches:
        pred_lookup = _lane_lookup(predicted_lanes[pred_index])
        gt_lookup = _lane_lookup(ground_truth_lanes[gt_index])
        shared_rows = set(pred_lookup) & set(gt_lookup)
        correct = sum(
            1 for y in shared_rows if abs(pred_lookup[y] - gt_lookup[y]) <= tolerance
        )
        metrics.true_positives += correct
        metrics.false_negatives += len(gt_lookup) - correct
        metrics.false_positives += len(pred_lookup) - correct
        metrics.matched_lanes += 1

    for index, lane in enumerate(ground_truth_lanes):
        if index not in matched_gt:
            metrics.false_negatives += len(_lane_lookup(lane))
    for index, lane in enumerate(predicted_lanes):
        if index not in matched_pred:
            metrics.false_positives += len(_lane_lookup(lane))
    return metrics


def score_frames(
    predictions: Iterable[Sequence[np.ndarray]],
    ground_truths: Iterable[Sequence[np.ndarray]],
    tolerance: float = 20.0,
) -> PointMetrics:
    """Aggregate :func:`score_frame` over aligned prediction/ground-truth lists."""
    total = PointMetrics()
    for predicted, ground_truth in zip(predictions, ground_truths, strict=False):
        total = total + score_frame(predicted, ground_truth, tolerance=tolerance)
    return total


def lane_iou(predicted: np.ndarray, ground_truth: np.ndarray, height: int, width: int, thickness: int = 5) -> float:
    """Pixel IoU between two rasterized lane polylines."""
    import cv2

    def rasterize(lane: np.ndarray) -> np.ndarray:
        canvas = np.zeros((height, width), dtype=np.uint8)
        points = np.asarray(lane, dtype=np.float64)
        if points.size:
            polyline = np.round(points).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [polyline], isClosed=False, color=1, thickness=thickness)
        return canvas

    pred_mask = rasterize(predicted)
    gt_mask = rasterize(ground_truth)
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred_mask, gt_mask).sum() / union)


def mask_miou(
    predicted_mask: np.ndarray,
    ground_truth_mask: np.ndarray,
    num_classes: int = 5,
    ignore_background: bool = True,
) -> float:
    """Mean IoU over classes present in the ground truth."""
    predicted = np.asarray(predicted_mask)
    ground_truth = np.asarray(ground_truth_mask)
    if predicted.shape != ground_truth.shape:
        raise ValueError(
            f"Mask shapes differ: {predicted.shape} vs {ground_truth.shape}"
        )

    start = 1 if ignore_background else 0
    ious: list[float] = []
    for class_id in range(start, num_classes):
        gt = ground_truth == class_id
        if not gt.any():
            continue
        pred = predicted == class_id
        union = np.logical_or(gt, pred).sum()
        ious.append(float(np.logical_and(gt, pred).sum() / union) if union else 0.0)
    return float(np.mean(ious)) if ious else 0.0
