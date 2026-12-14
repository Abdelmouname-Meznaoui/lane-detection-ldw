from __future__ import annotations

import numpy as np
import pytest

from lanedet.metrics import (
    lane_distance,
    mask_miou,
    match_lanes,
    score_frame,
    score_frames,
)


def lane(xs, ys):
    return np.asarray(list(zip(xs, ys, strict=False)), dtype=np.float64)


def test_lane_distance_uses_shared_rows_only():
    a = lane([10, 20, 30], [100, 110, 120])
    b = lane([12, 22, 32, 40], [100, 110, 120, 130])
    distance, shared = lane_distance(a, b)
    assert distance == pytest.approx(2.0)
    assert shared == 3


def test_perfect_prediction_scores_one():
    gt = [lane([100, 110, 120], [200, 210, 220]), lane([300, 310, 320], [200, 210, 220])]
    metrics = score_frame(gt, gt, tolerance=20)
    assert metrics.f1 == pytest.approx(1.0)
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.matched_lanes == 2


def test_offset_within_tolerance_counts_as_correct():
    gt = [lane([100, 110, 120], [200, 210, 220])]
    pred = [lane([115, 125, 135], [200, 210, 220])]
    metrics = score_frame(pred, gt, tolerance=20)
    assert metrics.true_positives == 3
    assert metrics.f1 == pytest.approx(1.0)


def test_offset_beyond_tolerance_is_false_positive_and_false_negative():
    gt = [lane([100, 110, 120], [200, 210, 220])]
    pred = [lane([140, 150, 160], [200, 210, 220])]
    metrics = score_frame(pred, gt, tolerance=20)
    assert metrics.true_positives == 0
    assert metrics.false_positives == 3
    assert metrics.false_negatives == 3
    assert metrics.f1 == 0.0


def test_missing_prediction_counts_false_negatives():
    gt = [lane([100, 110], [200, 210])]
    metrics = score_frame([], gt)
    assert metrics.false_negatives == 2
    assert metrics.accuracy == 0.0


def test_extra_prediction_counts_false_positives():
    pred = [lane([100, 110], [200, 210])]
    metrics = score_frame(pred, [])
    assert metrics.false_positives == 2


def test_lane_matching_is_one_to_one_and_order_independent():
    gt_left = lane([100, 110], [200, 210])
    gt_right = lane([300, 310], [200, 210])
    pred_right = lane([302, 312], [200, 210])
    pred_left = lane([102, 112], [200, 210])
    matches = match_lanes([pred_right, pred_left], [gt_left, gt_right])
    assert len(matches) == 2
    assert {pred for pred, _, _ in matches} == {0, 1}
    assert {gt for _, gt, _ in matches} == {0, 1}


def test_score_frames_aggregates():
    gt = [lane([100, 110], [200, 210])]
    metrics = score_frames([gt, []], [gt, gt])
    assert metrics.true_positives == 2
    assert metrics.false_negatives == 2
    assert metrics.accuracy == pytest.approx(0.5)


def test_mask_miou_perfect_and_partial():
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[2:5, 2:5] = 1
    gt[6:8, 6:8] = 2
    assert mask_miou(gt, gt) == pytest.approx(1.0)

    pred = gt.copy()
    pred[2:5, 2:5] = 0
    score = mask_miou(pred, gt)
    # Class 1 is completely missed, class 2 is perfect.
    assert score == pytest.approx(0.5)
