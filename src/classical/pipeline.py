"""Backwards-compatible import for the original notebook."""

from lanedet.classical.pipeline import (
    LaneDetection,
    LaneDetector,
    LaneFit,
    Segment,
    TemporalLaneTracker,
    process_frame,
)

__all__ = [
    "LaneDetection",
    "LaneDetector",
    "LaneFit",
    "Segment",
    "TemporalLaneTracker",
    "process_frame",
]
