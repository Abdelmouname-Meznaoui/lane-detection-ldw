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
Run evaluation to produce these images in `runs/`:

| Image | Description |
|-------|-------------|
| `docs/images/classical_detection.jpg` | Classical Canny/Hough detected lanes on synthetic road |
| `docs/images/classical_detection_result.jpg` | Classical result with F1 score and centered/departure label |
| `docs/images/deep_segmentation.jpg` | U-Net 5-class segmentation mask output |
| `docs/images/deep_lane_detection.jpg` | U-Net predicted lane lines on synthetic image |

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
