# Pap-Tile Cervical Screening: Reproducible WSI Preprocessing & YOLOv8x Analysis

A reproducible, config-driven pipeline implementing **Pap-Tile** (2D integral-image Whole Slide Image patch filtering) and comparative analysis of **YOLOv8x** semi-supervised pseudo-labeling scenarios for cervical cancer screening.

## Reproduce from a Clean Clone

### Requirements
- [Pixi](https://pixi.sh/) installed
- Standard CPU-only machine (tested on `linux-64`, `osx-arm64`, `osx-64`, and `win-64`; runs in under 1 minute on CPU with no GPU required)

### Commands
```bash
git clone https://github.com/RnPrayoga/pap-tile-cervical-screening.git
cd pap-tile-cervical-screening
pixi install --locked
pixi run reproduce
```

### Expected Outputs
Running `pixi run reproduce` executes the full chain (`download` -> `paptile` -> `analyze` -> `report`) and generates:
- `data/raw/public_cytology_slide.png` — deterministic 2048x2048 public verification slide (SHA-256 verified against `metadata/checksums.sha256`)
- `data/processed/tile_coordinates.csv` & `data/processed/patches/` — retained 512x512 patches with global `(x, y)` coordinates
- `results/paptile_verification_summary.json` — tile retention and rejection breakdown
- `results/paptile_threshold_sensitivity.csv` — saturation/sharpness threshold sweep table
- `results/wsi_benchmark_summary.csv` — derived throughput and retention summary for clinical WSI benchmarks
- `results/scenario_comparison_summary.csv` — Scenario 1 vs Scenario 2 training speedup and class-imbalance reduction
- `reports/pap-tile-report.html` — self-contained Quarto HTML report with all dynamically rendered tables, figures, and runtime software versions

## Repository Layout
```text
.
├── config/config.yaml                # Centralized Pap-Tile & YOLOv8x reference parameters
├── src/pap_tile/core.py              # O(1) 2D integral-image saturation & sharpness scoring
├── scripts/
│   ├── download_data.py              # Public verification slide generator & SHA-256 verifier
│   ├── run_paptile.py                # Tile extraction, coordinate export, and sensitivity sweep
│   └── analyze_scenarios.py          # WSI benchmark & YOLOv8x scenario comparison summaries
├── data/
│   ├── raw/                          # Generated public verification slide (gitignored)
│   ├── processed/                    # Extracted patches & coordinate CSV (gitignored)
│   └── metrics/                      # Non-sensitive aggregate thesis benchmark CSVs
├── metadata/
│   ├── sources.tsv                   # Data provenance and licensing table
│   ├── data-dictionary.md            # Schema documentation
│   └── checksums.sha256              # SHA-256 verification hash
├── reports/pap-tile-report.qmd       # Literate Quarto report source
├── results/                          # Generated JSON/CSV outputs (gitignored)
├── .github/workflows/reproduce.yml   # Clean-clone CI verification workflow
├── pixi.toml & pixi.lock             # Locked cross-platform software environment
├── CITATION.cff                      # Machine-readable citation metadata
└── LICENSE                           # MIT License for source code
```

## Data Availability Statement
Clinical Whole Slide Images (WSIs) collected in collaboration with RS YARSI and PT PathGen are restricted under institutional data-privacy agreements and are not publicly distributed in this repository. To ensure full end-to-end computational reproducibility without exposing patient data:
1. The Pap-Tile filtering and coordinate-extraction pipeline is verified on a deterministic 2048x2048 public microscopy slide built from `skimage.data.immunohistochemistry()` (CC0 / Public Domain) by `scripts/download_data.py` and checked against `metadata/checksums.sha256`.
2. Aggregate, non-identifiable thesis benchmark counts (`data/metrics/wsi_paptile_benchmark.csv` and `data/metrics/training_scenarios_summary.csv`, licensed CC BY 4.0) are included to reproduce the comparative WSI throughput and YOLOv8x Scenario 1 vs Scenario 2 analyses.
3. All derived tables, patches, and the final HTML report are regenerated from scratch via `pixi run reproduce`.

## Citation
If you use this pipeline, please cite it via GitHub's **Cite this repository** button or `CITATION.cff` (ORCID: [0009-0009-0518-1860](https://orcid.org/0009-0009-0518-1860)).

## Licenses
- **Source code:** [MIT License](LICENSE)
- **Report text & aggregate thesis metrics (`data/metrics/`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Public verification slide base image (`skimage.data.immunohistochemistry()`):** CC0 / Public Domain
