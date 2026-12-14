from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from lanedet.data import FrameLabel
from lanedet.deep.dataset import TuSimpleSegmentationDataset
from lanedet.deep.unet import UNet, count_parameters


def test_unet_output_shape_and_parameters():
    model = UNet(in_channels=3, num_classes=5, base_channels=8)
    model.eval()
    with torch.inference_mode():
        output = model(torch.randn(2, 3, 64, 96))
    assert output.shape == (2, 5, 64, 96)
    assert torch.isfinite(output).all()
    assert count_parameters(model) > 0


def test_unet_handles_non_power_of_two_inputs():
    model = UNet(base_channels=4).eval()
    with torch.inference_mode():
        output = model(torch.randn(1, 3, 73, 91))
    assert output.shape == (1, 5, 73, 91)


def _make_frame(tmp_path: Path, width: int = 96, height: int = 64) -> FrameLabel:
    image = np.full((height, width, 3), 80, dtype=np.uint8)
    cv2.line(image, (20, height - 1), (40, 10), (240, 240, 240), 5)
    cv2.line(image, (70, height - 1), (55, 10), (240, 240, 240), 5)
    image_path = tmp_path / "frame.jpg"
    assert cv2.imwrite(str(image_path), image)

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[:, 19:22] = 2
    mask[:, 69:72] = 3
    mask_path = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask_path), mask)

    h_samples = np.arange(10, height, 10, dtype=np.int32)
    lanes = [
        np.asarray([[20.0, float(y)] for y in h_samples]),
        np.asarray([[70.0, float(y)] for y in h_samples]),
    ]
    return FrameLabel(
        raw_file="clips/test/1/20.jpg",
        image_path=image_path,
        mask_path=mask_path,
        h_samples=h_samples,
        lanes=lanes,
    )


def test_dataset_returns_normalized_image_and_class_mask(tmp_path: Path):
    frame = _make_frame(tmp_path)
    dataset = TuSimpleSegmentationDataset([frame], image_size=(32, 48), augment=False)
    image, mask = dataset[0]
    assert image.shape == (3, 32, 48)
    assert image.dtype == torch.float32
    assert mask.shape == (32, 48)
    assert mask.dtype == torch.int64
    assert set(torch.unique(mask).tolist()).issubset({0, 1, 2, 3, 4})
    assert 1 in torch.unique(mask).tolist()


def test_dataset_horizontal_flip_swaps_lane_classes(tmp_path: Path, monkeypatch):
    frame = _make_frame(tmp_path)
    dataset = TuSimpleSegmentationDataset([frame], image_size=(64, 96), augment=True, color_jitter=0.0)
    monkeypatch.setattr(np.random, "random", lambda: 0.0)
    monkeypatch.setattr(np.random, "uniform", lambda low, high: 0.0)
    _, mask = dataset[0]
    values = set(torch.unique(mask).tolist())
    assert values.issubset({0, 1, 2, 3, 4})
    # Class 1 and 2 markers should now be swapped to 4 and 3 respectively.
    assert 4 in values
    assert 3 in values
    assert 1 not in values
