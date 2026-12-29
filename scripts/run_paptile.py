#!/usr/bin/env python3
"""Run Pap-Tile extraction on the public verification slide and sweep threshold sensitivity."""

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pap_tile.core import evaluate_tiles  # noqa: E402

CONFIG_PATH = ROOT / "config" / "config.yaml"


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    pt_cfg = cfg["paptile"]
    slide_path = ROOT / cfg["paths"]["raw_slide"]
    proc_dir = ROOT / cfg["paths"]["processed_dir"]
    res_dir = ROOT / cfg["paths"]["results_dir"]
    patch_dir = proc_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    rgb = np.array(Image.open(slide_path).convert("RGB"))

    t0 = time.perf_counter()
    records = evaluate_tiles(
        rgb,
        tile_size=pt_cfg["tile_size"],
        stride=pt_cfg["stride"],
        downsample_factor=pt_cfg["downsample_factor"],
        min_saturation=pt_cfg["min_saturation"],
        min_cell_fraction=pt_cfg["min_cell_fraction"],
        min_sharpness=pt_cfg["min_sharpness"],
    )
    elapsed = time.perf_counter() - t0

    df = pd.DataFrame(records)
    df.to_csv(proc_dir / "tile_coordinates.csv", index=False)

    # Save retained patches with global (x, y) coordinates in filename
    ts = pt_cfg["tile_size"]
    for row in df[df["keep"]].itertuples(index=False):
        patch = rgb[row.y : row.y + ts, row.x : row.x + ts]
        Image.fromarray(patch).save(patch_dir / f"{row.tile_id}_x{row.x}_y{row.y}.png")

    summary = {
        "slide_width": int(rgb.shape[1]),
        "slide_height": int(rgb.shape[0]),
        "tile_size": int(ts),
        "total_candidates": int(len(df)),
        "retained_tiles": int(df["keep"].sum()),
        "rejected_background": int((df["status"] == "rejected_background").sum()),
        "rejected_blur": int((df["status"] == "rejected_blur").sum()),
        "rejected_low_cell_fraction": int((df["status"] == "rejected_low_cell_fraction").sum()),
        "retention_rate_pct": round(100.0 * float(df["keep"].mean()), 2),
        "runtime_sec": round(float(elapsed), 4),
    }
    (res_dir / "paptile_verification_summary.json").write_text(json.dumps(summary, indent=2))

    # Threshold sensitivity grid
    sens_rows = []
    for min_sat in pt_cfg["sensitivity_saturation"]:
        for min_sharp in pt_cfg["sensitivity_sharpness"]:
            sweep = evaluate_tiles(
                rgb,
                tile_size=ts,
                stride=pt_cfg["stride"],
                downsample_factor=pt_cfg["downsample_factor"],
                min_saturation=min_sat,
                min_cell_fraction=pt_cfg["min_cell_fraction"],
                min_sharpness=min_sharp,
            )
            sdf = pd.DataFrame(sweep)
            sens_rows.append({
                "min_saturation": float(min_sat),
                "min_sharpness": float(min_sharp),
                "retained_tiles": int(sdf["keep"].sum()),
                "retention_rate_pct": round(100.0 * float(sdf["keep"].mean()), 2),
                "rejected_background": int((sdf["status"] == "rejected_background").sum()),
                "rejected_blur": int((sdf["status"] == "rejected_blur").sum()),
            })
    pd.DataFrame(sens_rows).to_csv(res_dir / "paptile_threshold_sensitivity.csv", index=False)

    print(
        f"Pap-Tile complete: {summary['retained_tiles']}/{summary['total_candidates']} tiles retained "
        f"({summary['retention_rate_pct']}%) in {summary['runtime_sec']}s"
    )


if __name__ == "__main__":
    main()
