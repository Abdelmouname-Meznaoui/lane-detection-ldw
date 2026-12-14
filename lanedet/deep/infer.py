"""Inference and evaluation for the deep lane segmenter."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ..config import ensure_dir, load_config
from ..data import DatasetPaths, load_class_mask, load_frame_labels
from ..metrics import PointMetrics, mask_miou, score_frame
from ..postprocess import probabilities_to_lanes
from ..visualize import draw_lane, save_image, side_by_side
from .dataset import IMAGENET_MEAN, IMAGENET_STD
from .train import resolve_device
from .unet import UNet


class LaneSegmenter:
    """Load a trained U-Net checkpoint and predict lane polylines."""

    def __init__(self, checkpoint: str | Path | dict[str, Any], device: str | None = None) -> None:
        if isinstance(checkpoint, (str, Path)):
            checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        else:
            checkpoint_data = checkpoint
        self.checkpoint = checkpoint_data
        self.config = checkpoint_data.get("config", {})
        self.image_size = tuple(checkpoint_data.get("image_size", (256, 512)))
        self.num_classes = int(checkpoint_data.get("num_classes", 5))
        self.device = resolve_device(device)
        self.model = UNet(
            in_channels=3,
            num_classes=self.num_classes,
            base_channels=int(checkpoint_data.get("base_channels", 24)),
        )
        self.model.load_state_dict(checkpoint_data["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict_probabilities(self, image: np.ndarray) -> np.ndarray:
        """Return ``(classes, H, W)`` foreground probabilities at source size."""
        if image is None:
            raise ValueError("image is None")
        original_height, original_width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32) / 255.0
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(tensor.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        logits = self.model(tensor)
        probabilities = F.softmax(logits, dim=1)[0].cpu().numpy()
        resized_probabilities = np.stack(
            [
                cv2.resize(probability, (original_width, original_height), interpolation=cv2.INTER_LINEAR)
                for probability in probabilities
            ],
            axis=0,
        )
        return resized_probabilities

    def predict_lanes(
        self,
        image: np.ndarray,
        h_samples: Sequence[int],
        threshold: float = 0.5,
        centroid_radius: int = 8,
        min_points: int = 5,
    ) -> list[np.ndarray]:
        probabilities = self.predict_probabilities(image)
        return probabilities_to_lanes(
            probabilities[1:],
            h_samples,
            threshold=threshold,
            centroid_radius=centroid_radius,
            min_points=min_points,
        )

    def predict_mask(self, image: np.ndarray) -> np.ndarray:
        return self.predict_probabilities(image).argmax(axis=0).astype(np.uint8)


def evaluate_checkpoint(
    checkpoint: str | Path,
    split: str = "test",
    limit: int | None = None,
    tolerance: float = 20.0,
    threshold: float = 0.5,
    output_dir: str | Path | None = None,
    save_examples: int = 0,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint on a labelled TuSimple split."""
    segmenter = LaneSegmenter(checkpoint)
    config = dict(segmenter.config)
    if config_path is not None:
        config = load_config(config_path)
    paths = DatasetPaths.from_config(config)
    labels_path = paths.labels_for_split(split)
    images_root = paths.images_for_split(split)
    frames = load_frame_labels(
        labels_path,
        images_root,
        paths.mask_root,
        limit=limit,
        require_images=True,
    )

    total = PointMetrics()
    ious: list[float] = []
    examples: list[np.ndarray] = []
    output_dir = ensure_dir(output_dir or f"runs/deep_eval_{split}")

    for index, frame in enumerate(tqdm(frames, desc=f"eval {split}")):
        image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        predicted_lanes = segmenter.predict_lanes(
            image,
            frame.h_samples,
            threshold=threshold,
        )
        total = total + score_frame(predicted_lanes, frame.lanes, tolerance=tolerance)

        if frame.mask_path is not None:
            ground_truth_mask = load_class_mask(frame.mask_path, max_lanes=segmenter.num_classes - 1)
            predicted_mask = segmenter.predict_mask(image)
            ious.append(mask_miou(predicted_mask, ground_truth_mask, num_classes=segmenter.num_classes))

        if index < save_examples:
            canvas = image.copy()
            for lane in frame.lanes:
                lane_points = np.asarray(lane, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [lane_points], False, (0, 0, 255), 4)
            for lane in predicted_lanes:
                draw_lane(canvas, lane, (80, 255, 80), 5)
            examples.append(canvas)

    if examples:
        contact = side_by_side(examples[: min(3, len(examples))], ["ground truth (red) / prediction (green)"] * len(examples[:3]))
        save_image(contact, output_dir / "examples.jpg")

    metrics = total.as_dict()
    metrics["mean_iou"] = float(np.mean(ious)) if ious else None
    metrics["frames"] = len(frames)
    metrics["split"] = split
    metrics["tolerance_px"] = tolerance
    metrics["threshold"] = threshold
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics
