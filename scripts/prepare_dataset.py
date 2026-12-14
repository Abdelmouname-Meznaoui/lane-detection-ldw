"""Prepare/verify the TuSimple dataset and write a split manifest.

The raw dataset is large and is intentionally git-ignored. This script checks
the expected layout and writes a small JSON manifest that is handy for reports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lanedet.config import ensure_dir, load_config
from lanedet.data import DatasetPaths, load_frame_labels, split_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/deep.yaml")
    parser.add_argument("--output", default="data/processed/manifest.json")
    parser.add_argument("--verify", action="store_true", help="check every image and mask path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = DatasetPaths.from_config(config)

    manifest: dict[str, object] = {"root": str(paths.root), "splits": {}}
    for split in ("train", "test"):
        frames = load_frame_labels(
            paths.labels_for_split(split),
            paths.images_for_split(split),
            paths.mask_root,
            require_images=args.verify,
        )
        if args.verify:
            missing_masks = [frame.raw_file for frame in frames if frame.mask_path is None]
            if missing_masks:
                raise SystemExit(f"{split}: {len(missing_masks)} frames have no mask, e.g. {missing_masks[:3]}")

        if split == "train":
            train_frames, val_frames = split_frames(
                frames,
                val_fraction=float(config.get("train", {}).get("val_fraction", 0.1)),
                seed=int(config.get("train", {}).get("seed", 42)),
            )
            split_info = {
                "frames": len(frames),
                "train": len(train_frames),
                "val": len(val_frames),
                "masks": sum(frame.mask_path is not None for frame in frames),
                "four_lane_labels": sum(len(frame.lanes) == 4 for frame in frames),
                "example_files": [frame.raw_file for frame in frames[:5]],
            }
        else:
            split_info = {
                "frames": len(frames),
                "masks": sum(frame.mask_path is not None for frame in frames),
                "four_lane_labels": sum(len(frame.lanes) == 4 for frame in frames),
                "example_files": [frame.raw_file for frame in frames[:5]],
            }
        manifest["splits"][split] = split_info
        print(f"{split}: {split_info}")

    output = Path(args.output)
    ensure_dir(output.parent)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
