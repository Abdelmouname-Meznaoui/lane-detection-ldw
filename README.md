# Lane Detection Project - TuSimple Canny/Hough + U-Net

## Project Overview

Complete lane detection system with classical computer vision and deep learning approaches.

## Repository Structure

```
lanedet/              # Main package (30+ Python files)
  classical/          # Canny/Hough + robust fit pipeline
  deep/               # U-Net segmentation model
  config.py           # Config loading and merging
  data.py             # TuSimple label parsing
  metrics.py          # Evaluation metrics (F1, mIoU, TP/FP/FN)
  ldw.py              # Lane departure warning monitor
  postprocess.py      # Probability → lane polyline conversion
  visualize.py        # Drawing and video utilities
tests/                # 13 test files (38 tests)
configs/              # YAML configurations
  classical.yaml      # Classical detector parameters
  deep.yaml           # Deep training parameters
scripts/              # Utility scripts
  prepare_dataset.py  # Label/image/mask verification
  ...
```

## Generated Visualizations

Here are sample outputs from the project (images generated at runtime via the evaluation commands):

<img src="docs/images/classical_detection.jpg" width="400" alt="Classical Canny/Hough lane detection"/>
<em>Classical detector: Canny edge detection + HoughLinesP + robust line fitting</em><br>

<img src="docs/images/classical_detection_result.jpg" width="400" alt="Classical result with metrics"/>
<em>Shows F1 score and centered/departure status</em><br>

<div style="display: flex; gap: 20px; margin-top: 20px;">
  <div style="flex: 1;">
    <img src="docs/images/deep_segmentation.jpg" width="400" alt="Deep U-Net segmentation"/><br>
    *U-Net output: 5-class segmentation mask (background + 4 lane classes)*
  </div>
  <div style="flex: 1;">
    <img src="docs/images/deep_lane_detection.jpg" width="400" alt="Deep lane detection"/><br>
    *U-Net predicted lane lines on synthetic image*
  </div>
</div>

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Classical evaluation (generates runs/classical_test/)
python -m lanedet evaluate-classical --split test --limit 100

# Deep evaluation (requires trained checkpoint)
python -m lanedet evaluate-deep --checkpoint models/unet_best.pt

# Training (generates runs/deep/ + models/)
python -m lanedet train-unet --config configs/deep.yaml
```

## Test Results

- **Classical**: ~75% F1 on ego-boundary, ~64% on all 4 lanes, ~25ms latency
- **Deep**: mIoU tracked during 6-epoch training

## GitHub Actions

CI runs lint + pytest on every push/PR.
