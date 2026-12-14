"""Torch datasets for TuSimple lane segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..data import FrameLabel, load_class_mask, points_to_mask, split_frames

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class TuSimpleSegmentationDataset(Dataset):
    """Load image/mask pairs for lane segmentation.

    Images are resized to ``image_size = (height, width)``. Masks are resized
    with nearest-neighbour interpolation to preserve class ids.
    """

    def __init__(
        self,
        frames: Sequence[FrameLabel],
        image_size: tuple[int, int] = (256, 512),
        augment: bool = False,
        normalize: bool = True,
        color_jitter: float = 0.15,
        max_lanes: int = 4,
    ) -> None:
        if not frames:
            raise ValueError("TuSimpleSegmentationDataset needs at least one frame")
        self.frames = list(frames)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.augment = augment
        self.normalize = normalize
        self.color_jitter = float(color_jitter)
        self.max_lanes = int(max_lanes)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        frame = self.frames[index]
        image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image {frame.image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = self._load_mask(frame)
        height, width = self.image_size
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            image, mask = self._augment(image, mask)

        image = image.astype(np.float32) / 255.0
        if self.normalize:
            image = (image - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
        target = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return tensor, target

    def _load_mask(self, frame: FrameLabel) -> np.ndarray:
        if frame.mask_path is not None and Path(frame.mask_path).exists():
            return load_class_mask(frame.mask_path, max_lanes=self.max_lanes)
        # Fallback for custom datasets that only ship point labels.
        image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image {frame.image_path}")
        return points_to_mask(
            frame.lanes,
            frame.h_samples,
            image.shape,
            thickness=20,
            max_lanes=self.max_lanes,
        )

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if np.random.random() < 0.5:
            image = image[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
            # Lane classes are ordered left-to-right: 1,2,3,4.
            if self.max_lanes == 4:
                swapped = mask.copy()
                swapped[mask == 1] = 4
                swapped[mask == 4] = 1
                swapped[mask == 2] = 3
                swapped[mask == 3] = 2
                mask = swapped
            else:
                present = sorted(int(value) for value in np.unique(mask) if value != 0)
                for new_value, old_value in zip(present, reversed(present), strict=False):
                    mask[old_value == 1] = new_value

        if self.color_jitter > 0:
            image_float = image.astype(np.float32)
            brightness = 1.0 + np.random.uniform(-self.color_jitter, self.color_jitter)
            contrast = 1.0 + np.random.uniform(-self.color_jitter, self.color_jitter)
            mean = image_float.mean(axis=(0, 1), keepdims=True)
            image_float = (image_float - mean) * contrast + mean
            image_float = image_float * brightness
            image = np.clip(image_float, 0, 255).astype(np.uint8)
        return image, mask


def build_datasets(
    frames: Sequence[FrameLabel],
    image_size: tuple[int, int],
    val_fraction: float,
    seed: int,
    max_train: int | None = None,
    max_val: int | None = None,
    color_jitter: float = 0.15,
    num_lanes: int = 4,
) -> tuple[TuSimpleSegmentationDataset, TuSimpleSegmentationDataset]:
    """Split frames and wrap them in train/validation datasets."""
    usable = [frame for frame in frames if frame.mask_path is not None]
    if not usable:
        raise ValueError("No frames with segmentation masks were found")
    train_frames, val_frames = split_frames(usable, val_fraction=val_fraction, seed=seed)
    if max_train is not None:
        train_frames = train_frames[:max_train]
    if max_val is not None:
        val_frames = val_frames[:max_val]
    train_dataset = TuSimpleSegmentationDataset(
        train_frames,
        image_size=image_size,
        augment=True,
        color_jitter=color_jitter,
        max_lanes=num_lanes,
    )
    val_dataset = TuSimpleSegmentationDataset(
        val_frames,
        image_size=image_size,
        augment=False,
        color_jitter=0.0,
        max_lanes=num_lanes,
    )
    return train_dataset, val_dataset
