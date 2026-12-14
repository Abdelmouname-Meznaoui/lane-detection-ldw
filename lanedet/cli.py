"""Command-line interface for training, evaluation and demos."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2

from .classical.pipeline import LaneDetector, TemporalLaneTracker
from .config import ensure_dir, load_config
from .data import DatasetPaths, load_frame_labels
from .deep.infer import evaluate_checkpoint
from .deep.train import train_model
from .evaluation import evaluate_classical
from .ldw import LaneDepartureMonitor
from .visualize import draw_detection, save_image, side_by_side, write_video


def _default_classical_config() -> str:
    return "configs/classical.yaml"


def _default_deep_config() -> str:
    return "configs/deep.yaml"


def _print_metrics(metrics: dict[str, Any]) -> None:
    if "ego" in metrics:
        ego = metrics["ego"]
        print(
            f"ego-boundary  F1={ego['f1']:.4f}  P={ego['precision']:.4f}  "
            f"R={ego['recall']:.4f}  FP={ego['fp']}  FN={ego['fn']}"
        )
        all_lanes = metrics["all_lanes"]
        print(
            f"all 4 lanes   F1={all_lanes['f1']:.4f}  P={all_lanes['precision']:.4f}  "
            f"R={all_lanes['recall']:.4f}"
        )
        print(f"latency       mean={metrics['latency_ms_mean']:.2f} ms  p95={metrics['latency_ms_p95']:.2f} ms")
    else:
        print(
            f"F1={metrics['f1']:.4f}  P={metrics['precision']:.4f}  R={metrics['recall']:.4f}  "
            f"accuracy={metrics['accuracy']:.4f}  mIoU={metrics.get('mean_iou')}"
        )
    print(f"frames        {metrics['frames']}")


def command_evaluate_classical(args: argparse.Namespace) -> None:
    metrics = evaluate_classical(
        args.config,
        split=args.split,
        limit=args.limit,
        tolerance=args.tolerance,
        output_dir=args.output,
        save_examples=args.examples,
    )
    _print_metrics(metrics)
    print(f"wrote {Path(args.output or f'runs/classical_{args.split}') / 'metrics.json'}")


def command_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    overrides: dict[str, Any] = {
        "train": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "device": args.device,
        }
    }
    # None values must not erase YAML defaults.
    overrides["train"] = {key: value for key, value in overrides["train"].items() if value is not None}
    from .config import deep_merge

    config = deep_merge(config, overrides)
    history = train_model(
        config,
        epochs=args.epochs,
        max_train=args.max_train,
        max_val=args.max_val,
        device=args.device,
        output_dir=args.output,
        checkpoint_dir=args.checkpoints,
    )
    print(
        f"best validation mIoU: {history.get('best_val_miou', 0.0):.4f}  "
        f"time: {history.get('total_seconds', 0.0):.0f}s"
    )


def command_evaluate_deep(args: argparse.Namespace) -> None:
    metrics = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        limit=args.limit,
        tolerance=args.tolerance,
        threshold=args.threshold,
        output_dir=args.output,
        save_examples=args.examples,
        config_path=args.config,
    )
    _print_metrics(metrics)
    print(f"wrote {Path(args.output or f'runs/deep_eval_{args.split}') / 'metrics.json'}")


def command_prepare(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    paths = DatasetPaths.from_config(config)
    for split in ("train", "test"):
        frames = load_frame_labels(
            paths.labels_for_split(split),
            paths.images_for_split(split),
            paths.mask_root,
            require_images=True,
        )
        with_masks = sum(1 for frame in frames if frame.mask_path is not None)
        with_four = sum(1 for frame in frames if len(frame.lanes) == 4)
        print(
            f"{split:5s}  frames={len(frames):5d}  masks={with_masks:5d}  "
            f"four-lane labels={with_four:5d}  images={paths.images_for_split(split)}"
        )
    if not args.verify_masks:
        return
    frames = load_frame_labels(paths.test_labels, paths.test_images, paths.mask_root, limit=10, require_images=True)
    for frame in frames:
        if frame.mask_path is None:
            raise SystemExit(f"missing segmentation mask for {frame.raw_file}")
        if not frame.mask_path.exists():
            raise SystemExit(f"mask path does not exist: {frame.mask_path}")
    print("sample masks verified")


def command_render(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    detector = LaneDetector(config)
    tracker = TemporalLaneTracker(alpha=float(config.get("temporal", {}).get("alpha", 0.65)))
    monitor = LaneDepartureMonitor(config.get("ldw"))
    output = Path(args.output)
    ensure_dir(output.parent)

    if args.image:
        image = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"could not read {args.image}")
        detection = detector.detect(image)
        detection = tracker.update(detection)
        warning = monitor.evaluate(detection)
        canvas = draw_detection(image, detection, warning)
        save_image(canvas, output)
        print(f"wrote {output}")
        return

    if args.clip:
        clip = Path(args.clip)
        paths = sorted(
            [path for path in clip.glob("*.jpg") if path.stem.isdigit()],
            key=lambda path: int(path.stem),
        )
        if not paths:
            raise SystemExit(f"no numbered .jpg frames in {clip}")
        if args.limit:
            paths = paths[: args.limit]
        frames = []
        examples = []
        for index, path in enumerate(paths):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            detection = tracker.update(detector.detect(image))
            warning = monitor.evaluate(detection)
            frames.append(draw_detection(image, detection, warning))
            if index in {0, len(paths) // 3, 2 * len(paths) // 3, len(paths) - 1}:
                examples.append(frames[-1])
        if output.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            save_image(examples[0], output)
        else:
            write_video(frames, output, fps=args.fps)
        if args.examples:
            save_image(side_by_side(examples, [f"frame {path.stem}" for path in paths[: len(examples)]]), args.examples)
        print(f"wrote {output}")
        return

    raise SystemExit("render needs --image or --clip")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lanedet",
        description="TuSimple lane detection, evaluation and lane-departure warning.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    classical = subparsers.add_parser("evaluate-classical", help="evaluate the Canny/Hough baseline")
    classical.add_argument("--config", default=_default_classical_config())
    classical.add_argument("--split", default="test", choices=["train", "val", "test"])
    classical.add_argument("--limit", type=int, default=None)
    classical.add_argument("--tolerance", type=float, default=20.0)
    classical.add_argument("--output", default=None)
    classical.add_argument("--examples", type=int, default=0)
    classical.set_defaults(func=command_evaluate_classical)

    train = subparsers.add_parser("train-unet", help="train the segmentation U-Net")
    train.add_argument("--config", default=_default_deep_config())
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--max-train", type=int, default=None)
    train.add_argument("--max-val", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--device", default=None)
    train.add_argument("--output", default=None)
    train.add_argument("--checkpoints", default=None)
    train.set_defaults(func=command_train)

    deep = subparsers.add_parser("evaluate-deep", help="evaluate a U-Net checkpoint")
    deep.add_argument("--checkpoint", default="models/unet_best.pt")
    deep.add_argument("--config", default=None)
    deep.add_argument("--split", default="test", choices=["train", "val", "test"])
    deep.add_argument("--limit", type=int, default=None)
    deep.add_argument("--tolerance", type=float, default=20.0)
    deep.add_argument("--threshold", type=float, default=0.5)
    deep.add_argument("--output", default=None)
    deep.add_argument("--examples", type=int, default=0)
    deep.set_defaults(func=command_evaluate_deep)

    prepare = subparsers.add_parser("prepare", help="check labels, images and masks")
    prepare.add_argument("--config", default=_default_deep_config())
    prepare.add_argument("--verify-masks", action="store_true")
    prepare.set_defaults(func=command_prepare)

    render = subparsers.add_parser("render", help="annotate an image or clip")
    render.add_argument("--config", default=_default_classical_config())
    render.add_argument("--image", default=None)
    render.add_argument("--clip", default=None)
    render.add_argument("--output", default="docs/images/render.jpg")
    render.add_argument("--examples", default=None)
    render.add_argument("--fps", type=float, default=20.0)
    render.add_argument("--limit", type=int, default=None)
    render.set_defaults(func=command_render)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
