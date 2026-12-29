# Data Dictionary

## 1. Public Verification Slide (`data/raw/public_cytology_slide.png`)
- **Format:** 2048 x 2048 RGB PNG (16 candidate 512 x 512 tiles), deterministically assembled from `skimage.data.immunohistochemistry()` with controlled blank-background, faint-cell, and Gaussian-blurred regions.
- **Purpose:** Enables clean-clone CPU verification of the Pap-Tile filtering and `(x, y)` coordinate extraction pipeline without distributing restricted clinical WSI files.

## 2. Aggregate Thesis Metrics (`data/metrics/`)
- `wsi_paptile_benchmark.csv`: Per-slide aggregate candidate tiles, retained Pap-Tile patches, processing time (seconds), and thin-cell patches rescued compared to standard CLAM.
- `training_scenarios_summary.csv`: Comparison of YOLOv8x fine-tuning under Scenario 1 (original imbalanced distribution) vs Scenario 2 (controlled undersampling) using pseudo-labels filtered at confidence threshold 0.40.
