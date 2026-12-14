"""Drawing helpers for lanes, masks and warning state."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from .classical.pipeline import LaneDetection, LaneFit
from .ldw import WarningState

Color = tuple[int, int, int]

GREEN: Color = (80, 220, 80)
RED: Color = (60, 60, 240)
YELLOW: Color = (40, 210, 240)
WHITE: Color = (245, 245, 245)
GREY: Color = (150, 150, 150)
ORANGE: Color = (40, 140, 250)


def draw_lane(
    canvas: np.ndarray,
    lane: LaneFit | np.ndarray,
    color: Color = GREEN,
    thickness: int = 5,
) -> np.ndarray:
    """Draw a ``LaneFit`` or an ``(N, 2)`` point array in place."""
    if isinstance(lane, LaneFit):
        points = lane.points(step=6)
    else:
        points = np.asarray(lane, dtype=np.float64)
    if points.size < 4:
        return canvas
    polyline = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [polyline], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    return canvas


def draw_lanes(
    canvas: np.ndarray,
    lanes: Iterable[LaneFit | np.ndarray],
    colors: Sequence[Color] | None = None,
    thickness: int = 5,
) -> np.ndarray:
    palette = list(colors or (GREEN, ORANGE, YELLOW, WHITE))
    for index, lane in enumerate(lanes):
        draw_lane(canvas, lane, palette[index % len(palette)], thickness)
    return canvas


def fill_corridor(
    canvas: np.ndarray,
    left: LaneFit | np.ndarray,
    right: LaneFit | np.ndarray,
    color: Color = GREEN,
    alpha: float = 0.22,
) -> np.ndarray:
    """Fill the ego-lane corridor between two boundaries."""
    left_points = left.points(step=6) if isinstance(left, LaneFit) else np.asarray(left)
    right_points = right.points(step=6) if isinstance(right, LaneFit) else np.asarray(right)
    if left_points.size < 4 or right_points.size < 4:
        return canvas
    polygon = np.vstack([left_points, right_points[::-1]])
    polygon = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [polygon], color=color)
    return cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0)


def _text_with_background(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: Color = WHITE,
    scale: float = 0.7,
    thickness: int = 2,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    cv2.rectangle(canvas, (x - 8, y - height - 8), (x + width + 8, y + baseline + 8), (25, 25, 25), -1)
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_detection(
    frame: np.ndarray,
    detection: LaneDetection,
    warning: WarningState | None = None,
    show_corridor: bool = True,
    show_hud: bool = True,
) -> np.ndarray:
    """Render a complete annotated frame."""
    canvas = frame.copy()
    if detection.left is not None and detection.right is not None and show_corridor:
        canvas = fill_corridor(canvas, detection.left, detection.right)
    if detection.left is not None:
        draw_lane(canvas, detection.left, GREEN, 5)
    if detection.right is not None:
        draw_lane(canvas, detection.right, GREEN, 5)

    if show_hud:
        status_color = WHITE
        if warning is not None:
            status_color = {
                "centered": GREEN,
                "warning": YELLOW,
                "critical": RED,
                "unknown": GREY,
            }[warning.status]
            _text_with_background(canvas, warning.label, (24, 52), status_color, 0.85, 2)
            if warning.offset_ratio is not None:
                _text_with_background(
                    canvas,
                    f"offset {100.0 * warning.offset_ratio:+.1f}%  width {warning.lane_width_px:.0f}px",
                    (24, 100),
                    WHITE,
                    0.58,
                    1,
                )
        _text_with_background(canvas, "classical lane detector", (24, canvas.shape[0] - 26), GREY, 0.52, 1)
    return canvas


def side_by_side(
    panels: Sequence[np.ndarray],
    labels: Sequence[str] | None = None,
    gap: int = 12,
    background: int = 18,
) -> np.ndarray:
    """Stack images horizontally, optionally with captions."""
    heights = [panel.shape[0] for panel in panels]
    target_height = max(heights)
    resized = []
    for panel in panels:
        if panel.shape[0] != target_height:
            scale = target_height / panel.shape[0]
            panel = cv2.resize(panel, (int(round(panel.shape[1] * scale)), target_height))
        resized.append(panel)

    width = sum(panel.shape[1] for panel in resized) + gap * (len(resized) - 1)
    canvas = np.full((target_height, width, 3), background, dtype=np.uint8)
    x = 0
    for panel in resized:
        canvas[:, x : x + panel.shape[1]] = panel
        x += panel.shape[1] + gap

    if labels:
        for index, label in enumerate(labels[: len(resized)]):
            x_offset = sum(panel.shape[1] + gap for panel in resized[:index])
            _text_with_background(canvas, label, (x_offset + 16, 36), WHITE, 0.62, 1)
    return canvas


def grid(panels: Sequence[np.ndarray], columns: int = 3, gap: int = 8, background: int = 18) -> np.ndarray:
    """Arrange images in a grid with equal cell sizes."""
    if not panels:
        raise ValueError("grid needs at least one image")
    rows = int(np.ceil(len(panels) / columns))
    cell_height = max(panel.shape[0] for panel in panels)
    cell_width = max(panel.shape[1] for panel in panels)
    canvas = np.full((rows * cell_height + (rows - 1) * gap, columns * cell_width + (columns - 1) * gap, 3), background, np.uint8)
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        y = row * (cell_height + gap)
        x = column * (cell_width + gap)
        resized = cv2.resize(panel, (cell_width, cell_height))
        canvas[y : y + cell_height, x : x + cell_width] = resized
    return canvas


def write_video(frames: Iterable[np.ndarray], path: str | Path, fps: float = 20.0) -> Path:
    """Write BGR frames to an MP4 file using OpenCV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for frame in frames:
            if writer is None:
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer for {path}")
            writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
    return path


def save_image(image: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write image {path}")
    return path
