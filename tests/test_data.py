from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from lanedet.data import (
    FrameLabel,
    ego_lane_indices,
    load_class_mask,
    load_frame_labels,
    mask_relative_path,
    mask_to_points,
    points_to_mask,
    split_frames,
)


def test_mask_relative_path_handles_clips_prefix():
    assert mask_relative_path("clips/0313-1/6040/20.jpg") == "0313-1/6040/20.png"
    assert mask_relative_path("other/20.jpg") == "other/20.png"


def test_points_to_mask_and_back_roundtrip():
    h_samples = list(range(100, 201, 10))
    lanes = [
        np.asarray([[90 + 0.2 * (y - 100), y] for y in h_samples]),
        np.asarray([[190 + 0.2 * (y - 100), y] for y in h_samples]),
    ]
    mask = points_to_mask(lanes, h_samples, (240, 320), thickness=5)
    assert mask.shape == (240, 320)
    assert set(np.unique(mask)) == {0, 1, 2}

    recovered = mask_to_points(mask, h_samples, min_pixels=1)
    assert len(recovered) == 2
    for original, extracted in zip(lanes, recovered, strict=False):
        assert np.allclose(original[:, 1], extracted[:, 1])
        assert np.max(np.abs(original[:, 0] - extracted[:, 0])) < 8


def test_load_frame_labels_filters_invalid_points(tmp_path: Path):
    labels = {
        "lanes": [[-2, 10, -2, 30, -2], [-2, -2, 50, 60, -2]],
        "h_samples": [100, 110, 120, 130, 140],
        "raw_file": "clips/0313-1/1/20.jpg",
    }
    label_file = tmp_path / "labels.jsonl"
    label_file.write_text(json.dumps(labels) + "\n", encoding="utf-8")
    frames = load_frame_labels(label_file, tmp_path)
    assert len(frames) == 1
    assert frames[0].lanes[0].tolist() == [[10.0, 110.0], [30.0, 130.0]]
    assert mask_relative_path(frames[0].raw_file) == "0313-1/1/20.png"


def _frame(raw_file: str, lanes: list[np.ndarray]) -> FrameLabel:
    return FrameLabel(
        raw_file=raw_file,
        image_path=Path("/tmp") / raw_file,
        mask_path=None,
        h_samples=np.arange(100, 201, 10),
        lanes=lanes,
    )


def test_split_frames_is_deterministic_and_disjoint():
    frames = [_frame(f"clips/0313-1/{index}/20.jpg", []) for index in range(100)]
    train_a, val_a = split_frames(frames, val_fraction=0.2, seed=7)
    train_b, val_b = split_frames(frames, val_fraction=0.2, seed=7)
    assert [f.raw_file for f in train_a] == [f.raw_file for f in train_b]
    assert [f.raw_file for f in val_a] == [f.raw_file for f in val_b]
    assert not ({f.raw_file for f in train_a} & {f.raw_file for f in val_a})
    assert len(val_a) == 20


def test_ego_lane_indices_selects_lanes_around_centre():
    lanes = [
        np.asarray([[100.0, 200.0]]),
        np.asarray([[400.0, 200.0]]),
        np.asarray([[600.0, 200.0]]),
        np.asarray([[900.0, 200.0]]),
    ]
    left, right = ego_lane_indices(lanes, image_width=1280, reference_y=200)
    assert left == 2
    assert right == 3


def test_load_class_mask_maps_png_values(tmp_path: Path):
    raw = np.zeros((20, 30), dtype=np.uint8)
    raw[2:5, 2:5] = 2
    raw[6:9, 6:9] = 5
    path = tmp_path / "mask.png"
    assert cv2.imwrite(str(path), raw)
    mask = load_class_mask(path)
    assert set(np.unique(mask)) == {0, 1, 4}
    assert mask[3, 3] == 1
    assert mask[7, 7] == 4


@pytest.mark.parametrize("val_fraction", [0.0, 1.0, -0.1])
def test_split_frames_rejects_invalid_fraction(val_fraction: float):
    with pytest.raises(ValueError):
        split_frames([], val_fraction=val_fraction)
