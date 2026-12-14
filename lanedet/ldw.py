"""Lane-departure warning based on the ego-lane centre offset."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .classical.pipeline import LaneDetection


@dataclass
class WarningState:
    status: str
    direction: str
    offset_px: float | None = None
    offset_ratio: float | None = None
    lane_width_px: float | None = None

    @property
    def label(self) -> str:
        if self.status == "unknown":
            return "LANES LOST"
        arrow = {"left": "<", "right": ">", "center": "|"}[self.direction]
        return f"{self.status.upper()} {arrow}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "direction": self.direction,
            "offset_px": self.offset_px,
            "offset_ratio": self.offset_ratio,
            "lane_width_px": self.lane_width_px,
            "label": self.label,
        }


class LaneDepartureMonitor:
    """Convert lane geometry into centered/warning/critical states.

    ``offset_ratio`` is the distance between the vehicle centre and the lane
    centre, normalised by the lane width. A positive value means the vehicle is
    right of the lane centre.
    """

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        config = config or {}
        self.warning_ratio = float(config.get("warning_ratio", 0.20))
        self.critical_ratio = float(config.get("critical_ratio", 0.38))
        self.alpha = float(config.get("smoothing", 0.5))
        self._last_offset: float | None = None

    def reset(self) -> None:
        self._last_offset = None

    def evaluate(self, detection: LaneDetection) -> WarningState:
        lane_width = detection.lane_width_px
        offset = detection.center_offset_px
        if lane_width is None or offset is None or lane_width <= 0:
            self._last_offset = None
            return WarningState("unknown", "center", offset, None, lane_width)

        if self._last_offset is not None:
            offset = self.alpha * offset + (1.0 - self.alpha) * self._last_offset
        self._last_offset = offset
        ratio = float(offset / lane_width)
        magnitude = abs(ratio)

        if magnitude <= self.warning_ratio:
            status = "centered"
        elif magnitude <= self.critical_ratio:
            status = "warning"
        else:
            status = "critical"

        if magnitude < 0.03:
            direction = "center"
        else:
            direction = "right" if ratio > 0 else "left"
        return WarningState(status, direction, float(offset), ratio, float(lane_width))
