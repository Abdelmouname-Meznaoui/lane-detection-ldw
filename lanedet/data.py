"""TuSimple label parsing, split handling and mask utilities."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import resolve_path

MAX_LANES = 4
MASK_LANE_VALUES = (2, 3, 4, 5)


@dataclass(frozen=True)
class DatasetPaths:
    """Locations of the TuSimple images, labels and segmentation masks."""

    root: Path
    train_images: Path
    test_images: Path
    mask_root: Path
    train_labels: Path
    test_labels: Path

    @classmethod
    def from_config(cls, config: dict, base_dir: str | Path | None = None) -> DatasetPaths:
        data = config.get("data", {})
        root = resolve_path(data.get("root", "data/raw"), base_dir)

        def under_root(value: str) -> Path:
            candidate = Path(value)
            return candidate if candidate.is_absolute() else root / candidate

        return cls(
            root=root,
            train_images=under_root(data.get("train_images", "train_set")),
            test_images=under_root(data.get("test_images", "test_set")),
            mask_root=under_root(data.get("mask_root", "train_set/seg_label")),
            train_labels=under_root(data.get("train_labels", "train_set/seg_label/train_val.jsonl")),
            test_labels=under_root(data.get("test_labels", "train_set/seg_label/test.jsonl")),
        )

    def images_for_split(self, split: str) -> Path:
        split = split.lower()
        if split in {"train", "val", "train_val"}:
            return self.train_images
        if split == "test":
            return self.test_images
        raise ValueError(f"Unknown split {split!r}; expected train, val or test")

    def labels_for_split(self, split: str) -> Path:
        split = split.lower()
        if split in {"train", "val", "train_val"}:
            return self.train_labels
        if split == "test":
            return self.test_labels
        raise ValueError(f"Unknown split {split!r}; expected train, val or test")


@dataclass
class FrameLabel:
    """One labelled TuSimple frame.

    ``lanes`` contains one ``(x, y)`` array per visible lane, with points
    ordered top-to-bottom. ``h_samples`` is the full row grid of the label
    file; points outside a lane are represented by ``-2`` in the raw file and
    removed here.
    """

    raw_file: str
    image_path: Path
    mask_path: Path | None
    h_samples: np.ndarray
    lanes: list[np.ndarray]

    @property
    def height(self) -> int:
        return int(self.h_samples.max()) + 1 if self.h_samples.size else 0

    def points_at(self, lane_index: int, rows: Iterable[int] | None = None) -> np.ndarray:
        lane = self.lanes[lane_index]
        if rows is None:
            return lane
        lookup = {int(y): float(x) for x, y in lane}
        points = [(lookup[int(y)], int(y)) for y in rows if int(y) in lookup]
        return np.asarray(points, dtype=np.float64)


def mask_relative_path(raw_file: str) -> str:
    """Map ``clips/0313-1/6040/20.jpg`` to ``0313-1/6040/20.png``."""
    stem = raw_file
    if stem.startswith("clips/"):
        stem = stem[len("clips/") :]
    return str(Path(stem).with_suffix(".png"))


def load_frame_labels(
    labels_path: str | Path,
    images_root: str | Path,
    mask_root: str | Path | None = None,
    limit: int | None = None,
    require_images: bool = False,
) -> list[FrameLabel]:
    """Read a TuSimple ``.jsonl`` label file."""
    labels_path = Path(labels_path)
    images_root = Path(images_root)
    mask_root = Path(mask_root) if mask_root is not None else None
    frames: list[FrameLabel] = []

    with labels_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            raw_file = record["raw_file"]
            h_samples = np.asarray(record["h_samples"], dtype=np.int32)

            lanes: list[np.ndarray] = []
            for raw_lane in record["lanes"]:
                points = [
                    (float(x), int(y))
                    for x, y in zip(raw_lane, h_samples, strict=False)
                    if int(x) >= 0
                ]
                if len(points) >= 2:
                    lanes.append(np.asarray(points, dtype=np.float64))

            image_path = images_root / raw_file
            mask_path = mask_root / mask_relative_path(raw_file) if mask_root is not None else None
            if require_images and not image_path.exists():
                raise FileNotFoundError(f"{labels_path}:{line_number}: missing image {image_path}")

            frames.append(
                FrameLabel(
                    raw_file=raw_file,
                    image_path=image_path,
                    mask_path=mask_path if mask_path is not None and mask_path.exists() else None,
                    h_samples=h_samples,
                    lanes=lanes,
                )
            )
            if limit is not None and len(frames) >= limit:
                break
    return frames


def split_frames(
    frames: Sequence[FrameLabel],
    val_fraction: float = 0.1,
    seed: int = 42,
    group_by_clip: bool = False,
) -> tuple[list[FrameLabel], list[FrameLabel]]:
    """Deterministically split frames into train/validation lists.

    TuSimple stores every labelled frame in its own clip folder, so a plain
    shuffled split is already leakage-free. ``group_by_clip`` is offered for
    custom datasets where several frames share a clip.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")

    rng = random.Random(seed)
    if group_by_clip:
        groups: dict[str, list[FrameLabel]] = {}
        for frame in frames:
            key = str(Path(frame.raw_file).parent)
            groups.setdefault(key, []).append(frame)
        keys = sorted(groups)
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_fraction)))
        val_keys = set(keys[:n_val])
        train = [f for f in frames if str(Path(f.raw_file).parent) not in val_keys]
        val = [f for f in frames if str(Path(f.raw_file).parent) in val_keys]
        return train, val

    indices = list(range(len(frames)))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(frames) * val_fraction)))
    val_indices = set(indices[:n_val])
    train = [frame for index, frame in enumerate(frames) if index not in val_indices]
    val = [frame for index, frame in enumerate(frames) if index in val_indices]
    return train, val


def points_to_mask(
    lanes: Sequence[np.ndarray],
    h_samples: Sequence[int],
    image_shape: Sequence[int],
    thickness: int = 30,
    max_lanes: int = MAX_LANES,
) -> np.ndarray:
    """Rasterize lane polylines into a ``uint8`` class mask.

    Background is ``0``; the first four lanes use class ids ``1..4``. This
    matches the converted TuSimple ``seg_label`` PNGs (which store ``2..5``).
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    h_array = np.asarray(list(h_samples), dtype=np.int32)

    for lane_index, lane in enumerate(list(lanes)[:max_lanes]):
        array = np.asarray(lane, dtype=np.float64)
        if array.ndim == 2 and array.shape[1] >= 2:
            raw_points = [(float(x), float(y)) for x, y in array[:, :2]]
        else:
            raw_points = [
                (float(x), float(y))
                for x, y in zip(array.reshape(-1), h_array, strict=False)
                if float(x) >= 0
            ]
        points = [
            (int(round(x)), int(round(y)))
            for x, y in raw_points
            if x >= 0
        ]
        color = lane_index + 1
        for start, end in zip(points[:-1], points[1:], strict=False):
            cv2.line(mask, start, end, color=color, thickness=thickness)
    return mask


def mask_to_points(
    mask: np.ndarray,
    h_samples: Sequence[int],
    min_pixels: int = 3,
) -> list[np.ndarray]:
    """Extract one polyline per non-background class from a class mask."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    lanes: list[np.ndarray] = []
    values = [int(value) for value in np.unique(mask) if int(value) != 0]
    for value in sorted(values):
        points: list[tuple[float, int]] = []
        for y in h_samples:
            y = int(y)
            if y < 0 or y >= mask.shape[0]:
                continue
            xs = np.flatnonzero(mask[y] == value)
            if xs.size >= min_pixels:
                points.append((float(xs.mean()), y))
        if len(points) >= 2:
            lanes.append(np.asarray(points, dtype=np.float64))
    return lanes


def load_class_mask(mask_path: str | Path, max_lanes: int = MAX_LANES) -> np.ndarray:
    """Load a TuSimple segmentation PNG as class indices ``0..max_lanes``."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask {mask_path}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    class_mask = np.zeros_like(mask, dtype=np.uint8)
    mapping = {value: index + 1 for index, value in enumerate(MASK_LANE_VALUES[:max_lanes])}
    for source, target in mapping.items():
        class_mask[mask == source] = target
    return class_mask


def ego_lane_indices(
    lanes: Sequence[np.ndarray],
    image_width: int,
    reference_y: float,
) -> tuple[int | None, int | None]:
    """Return the indices of the ego-lane left and right boundaries.

    The ego lane is defined as the pair of lanes straddling the image centre at
    ``reference_y`` (usually around 70-75% of the image height). Outer lanes
    are ignored, which makes the classical two-line detector comparable with
    the four-lane deep model.
    """
    if not lanes:
        return None, None

    centre = image_width / 2.0
    left_candidates: list[tuple[float, int]] = []
    right_candidates: list[tuple[float, int]] = []
    for index, lane in enumerate(lanes):
        array = np.asarray(lane, dtype=np.float64)
        if array.size == 0:
            continue
        closest = float(array[np.argmin(np.abs(array[:, 1] - reference_y)), 0])
        if closest <= centre:
            left_candidates.append((closest, index))
        if closest >= centre:
            right_candidates.append((closest, index))

    left = max(left_candidates, key=lambda item: item[0])[1] if left_candidates else None
    right = min(right_candidates, key=lambda item: item[0])[1] if right_candidates else None
    if left == right:
        right = None
    return left, right


def draw_label_overlay(image: np.ndarray, label: FrameLabel, color: tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
    """Draw ground-truth lane polylines on ``image``."""
    canvas = image.copy()
    for lane in label.lanes:
        points = np.asarray(lane, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [points], isClosed=False, color=color, thickness=4)
    return canvas
