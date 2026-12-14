from __future__ import annotations

import numpy as np
import pytest

from lanedet.postprocess import (
    class_mask_to_lanes,
    probabilities_to_lanes,
    sort_lanes,
)


def _ridge(width: int, height: int, centre: int, sigma: float = 3.0) -> np.ndarray:
    xs = np.arange(width, dtype=np.float32)
    profile = np.exp(-0.5 * ((xs - centre) / sigma) ** 2)
    return np.tile(profile, (height, 1))


def test_probabilities_to_lanes_extracts_ridges():
    height, width = 100, 300
    probabilities = np.stack(
        [
            _ridge(width, height, 80),
            _ridge(width, height, 220),
        ]
    )
    rows = list(range(20, 91, 10))
    lanes = probabilities_to_lanes(probabilities, rows, threshold=0.5, min_points=5)
    assert len(lanes) == 2
    assert lanes[0][:, 0].mean() == pytest.approx(80, abs=1.5)
    assert lanes[1][:, 0].mean() == pytest.approx(220, abs=1.5)
    assert np.all(np.diff(lanes[0][:, 1]) > 0)


def test_probabilities_to_lanes_rejects_low_confidence():
    height, width = 40, 100
    probabilities = np.full((1, height, width), 0.1, dtype=np.float32)
    lanes = probabilities_to_lanes(probabilities, [10, 20, 30], threshold=0.5)
    assert lanes == []


def test_class_mask_to_lanes():
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[:, 40:45] = 1
    mask[:, 150:155] = 2
    lanes = class_mask_to_lanes(mask, list(range(20, 91, 10)), min_points=5)
    assert len(lanes) == 2
    assert lanes[0][:, 0].mean() == pytest.approx(42, abs=1)
    assert lanes[1][:, 0].mean() == pytest.approx(152, abs=1)


def test_sort_lanes_left_to_right():
    near = np.asarray([[10.0, 500.0], [20.0, 400.0]])
    far = np.asarray([[300.0, 500.0], [310.0, 400.0]])
    lanes = sort_lanes([far, near])
    assert lanes[0][0, 0] == 10
    assert lanes[1][0, 0] == 300
