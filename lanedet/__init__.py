"""Lane detection and lane-departure warning for the TuSimple benchmark.

The package contains two complementary detectors:

* :mod:`lanedet.classical` - a dependency-light Canny/Hough + robust fitting
  baseline that detects the two ego-lane boundaries.
* :mod:`lanedet.deep` - a small U-Net that segments all four lane markings and
  is trained on the TuSimple segmentation labels.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
