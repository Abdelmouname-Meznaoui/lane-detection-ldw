"""Configuration helpers shared by the classical and deep pipelines."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config, optionally merging ``overrides`` on top."""
    config: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise TypeError(f"{config_path} must contain a YAML mapping, got {type(loaded).__name__}")
        config = loaded
    if overrides:
        config = deep_merge(config, overrides)
    return config


def resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    """Resolve ``path`` against ``root`` (default: project root)."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return Path(root or PROJECT_ROOT) / candidate


def roi_vertices(shape: Sequence[int], roi_config: Mapping[str, Any] | Iterable[Sequence[float]]) -> np.ndarray:
    """Build an OpenCV ROI polygon from normalized corner ratios.

    ``shape`` follows OpenCV's ``(height, width, ...)`` convention. When
    ``roi_config`` already contains points, they are treated as normalized
    ``(x, y)`` pairs when all coordinates are in ``[0, 1]`` and as pixels
    otherwise.
    """
    height, width = int(shape[0]), int(shape[1])
    if isinstance(roi_config, Mapping):
        order = ("bottom_left", "top_left", "top_right", "bottom_right")
        points = [roi_config[name] for name in order]
        normalized = True
    else:
        points = list(roi_config)
        array = np.asarray(points, dtype=np.float64)
        normalized = bool(array.size and array.min() >= 0.0 and array.max() <= 1.0)

    vertices: list[tuple[int, int]] = []
    for point in points:
        x, y = float(point[0]), float(point[1])
        if normalized:
            x, y = x * width, y * height
        vertices.append((int(round(x)), int(round(y))))
    return np.asarray([vertices], dtype=np.int32)


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (including parents) and return it."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
