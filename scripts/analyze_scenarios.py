#!/usr/bin/env python3
"""Compute comparative summaries for WSI Pap-Tile benchmarks and YOLOv8x fine-tuning scenarios."""

from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    res_dir = ROOT / cfg["paths"]["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)

    wsi_df = pd.read_csv(ROOT / cfg["paths"]["wsi_benchmark_csv"])
    wsi_df["retention_rate_pct"] = (100.0 * wsi_df["retained_patches"] / wsi_df["candidate_tiles"]).round(2)
    wsi_df["tiles_per_sec"] = (wsi_df["candidate_tiles"] / wsi_df["runtime_sec"]).round(1)
    wsi_df.to_csv(res_dir / "wsi_benchmark_summary.csv", index=False)

    sc_df = pd.read_csv(ROOT / cfg["paths"]["scenarios_csv"])
    base_time = float(sc_df.loc[sc_df["scenario"] == "Scenario_1", "training_time_min"].iloc[0])
    base_ratio = float(sc_df.loc[sc_df["scenario"] == "Scenario_1", "normal_to_abnormal_ratio"].iloc[0])
    sc_df["speedup_vs_s1"] = (base_time / sc_df["training_time_min"]).round(2)
    sc_df["imbalance_reduction_vs_s1"] = (base_ratio / sc_df["normal_to_abnormal_ratio"]).round(2)
    sc_df.to_csv(res_dir / "scenario_comparison_summary.csv", index=False)

    print("WSI Benchmark Summary:")
    print(wsi_df[["slide_id", "candidate_tiles", "retained_patches", "retention_rate_pct", "runtime_sec"]].to_string(index=False))
    print("\nTraining Scenario Comparison:")
    print(sc_df[["scenario", "n_patches", "normal_to_abnormal_ratio", "training_time_min", "speedup_vs_s1"]].to_string(index=False))


if __name__ == "__main__":
    main()
