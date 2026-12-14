"""Training loop for the TuSimple U-Net."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import ensure_dir, load_config
from ..data import DatasetPaths, load_frame_labels
from ..metrics import mask_miou
from .dataset import build_datasets
from .unet import UNet, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str | None) -> torch.device:
    requested = (requested or "auto").lower()
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    probabilities = F.softmax(logits, dim=1)
    target_one_hot = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probabilities * target_one_hot).sum(dims)
    cardinality = probabilities.sum(dims) + target_one_hot.sum(dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    # The background dominates; average over foreground lanes only.
    return 1.0 - dice[1:].mean()


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    dice_weight: float,
) -> float:
    model.train()
    running = 0.0
    for images, masks in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks)
        if dice_weight > 0:
            loss = loss + dice_weight * soft_dice_loss(logits, masks, num_classes)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        running += float(loss.detach().item())
    return running / max(1, len(loader))


@torch.inference_mode()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float]:
    model.eval()
    running = 0.0
    ious: list[float] = []
    for images, masks in tqdm(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        running += float(criterion(logits, masks).item())
        predictions = logits.argmax(dim=1).cpu().numpy()
        targets = masks.cpu().numpy()
        for prediction, target in zip(predictions, targets, strict=False):
            ious.append(mask_miou(prediction, target, num_classes=num_classes))
    return running / max(1, len(loader)), float(np.mean(ious)) if ious else 0.0


def train_model(
    config: dict[str, Any] | str | Path,
    epochs: int | None = None,
    max_train: int | None = None,
    max_val: int | None = None,
    device: str | None = None,
    output_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: str | Path | None = None,
) -> dict[str, Any]:
    """Train a U-Net and return the run history."""
    if isinstance(config, (str, Path)):
        config = load_config(config)

    paths = DatasetPaths.from_config(config)
    train_config = config.get("train", {})
    image_size = tuple(config.get("image_size", (256, 512)))
    seed = int(train_config.get("seed", 42))
    seed_everything(seed)

    frames = load_frame_labels(paths.train_labels, paths.train_images, paths.mask_root, require_images=True)
    train_dataset, val_dataset = build_datasets(
        frames,
        image_size=(int(image_size[0]), int(image_size[1])),
        val_fraction=float(train_config.get("val_fraction", 0.1)),
        seed=seed,
        max_train=max_train if max_train is not None else train_config.get("max_train"),
        max_val=max_val if max_val is not None else train_config.get("max_val"),
        color_jitter=float(train_config.get("color_jitter", 0.15)),
        num_lanes=int(config.get("data", {}).get("num_lanes", 4)),
    )

    batch_size = int(train_config.get("batch_size", 8))
    num_workers = int(train_config.get("num_workers", 0))
    pin_memory = device in (None, "auto") and torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    num_classes = int(config.get("data", {}).get("num_classes", 5))
    base_channels = int(train_config.get("base_channels", 24))
    model = UNet(in_channels=3, num_classes=num_classes, base_channels=base_channels)
    device_object = resolve_device(device or train_config.get("device"))
    model = model.to(device_object)

    class_weights = train_config.get("class_weights", [0.3, 1.0, 1.0, 1.0, 1.0])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device_object))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.get("lr", 1e-3)),
        weight_decay=float(train_config.get("weight_decay", 1e-4)),
    )
    total_epochs = int(epochs if epochs is not None else train_config.get("epochs", 6))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_epochs))

    output_dir = ensure_dir(output_dir or train_config.get("output_dir", "runs/deep"))
    checkpoint_dir = ensure_dir(checkpoint_dir or train_config.get("checkpoint_dir", "models"))
    start_epoch = 0
    best_iou = -1.0
    history: dict[str, Any] = {
        "config": config,
        "epochs": [],
        "device": str(device_object),
        "parameters": count_parameters(model),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "images_per_second": None,
        "checkpoint": None,
    }

    if resume is not None:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint.get("optimizer", optimizer.state_dict()))
        start_epoch = int(checkpoint.get("epoch", 0))
        best_iou = float(checkpoint.get("val_miou", -1.0))
        history = checkpoint.get("history", history)

    started = time.time()
    for epoch in range(start_epoch, total_epochs):
        epoch_started = time.time()
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device_object,
            num_classes,
            float(train_config.get("dice_weight", 0.5)),
        )
        val_loss, val_iou = validate_epoch(model, val_loader, criterion, device_object, num_classes)
        scheduler.step()

        epoch_seconds = time.time() - epoch_started
        entry = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_miou": val_iou,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": epoch_seconds,
            "images_per_second": len(train_dataset) / epoch_seconds if epoch_seconds else 0.0,
        }
        history["epochs"].append(entry)
        print(
            f"epoch {epoch + 1}/{total_epochs}  train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  val_mIoU={val_iou:.4f}  {epoch_seconds:.1f}s"
        )

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "val_miou": val_iou,
            "config": config,
            "image_size": [int(image_size[0]), int(image_size[1])],
            "num_classes": num_classes,
            "base_channels": base_channels,
            "history": history,
        }
        torch.save(checkpoint, checkpoint_dir / "unet_last.pt")
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(checkpoint, checkpoint_dir / "unet_best.pt")
            history["checkpoint"] = str(checkpoint_dir / "unet_best.pt")

    history["best_val_miou"] = best_iou
    history["total_seconds"] = time.time() - started
    history["images_per_second"] = (
        len(train_dataset) * max(1, total_epochs - start_epoch) / history["total_seconds"]
        if history["total_seconds"]
        else None
    )
    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return history
