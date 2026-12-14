"""Backwards-compatible dataset helpers.

The original project only had ``points_to_mask``. The full dataset and U-Net
live in :mod:`lanedet.deep`.
"""

from lanedet.data import points_to_mask
from lanedet.deep.dataset import TuSimpleSegmentationDataset, build_datasets

__all__ = ["points_to_mask", "TuSimpleSegmentationDataset", "build_datasets"]
