"""Core Pap-Tile tissue filtering and O(1) 2D integral-image patch scoring."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import sobel


def build_integral_image(arr: np.ndarray) -> np.ndarray:
    """Return a zero-padded 2D summed-area table (integral image)."""
    out = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    out[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    return out


def box_sum(integral: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> float:
    """Compute the exact sum over [y0:y1, x0:x1] in O(1) time."""
    return float(
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )


def compute_feature_maps(rgb: np.ndarray, downsample_factor: int = 4) -> dict[str, np.ndarray]:
    """Compute saturation and sharpness maps on a downsampled slide view."""
    ds = rgb[::downsample_factor, ::downsample_factor].astype(np.float32) / 255.0

    c_max = ds.max(axis=2)
    c_min = ds.min(axis=2)
    saturation = np.where(c_max > 1e-6, (c_max - c_min) / (c_max + 1e-6), 0.0)

    gray = 0.299 * ds[:, :, 0] + 0.587 * ds[:, :, 1] + 0.114 * ds[:, :, 2]
    gx = sobel(gray, axis=1) / 8.0
    gy = sobel(gray, axis=0) / 8.0
    sharpness = np.hypot(gx, gy)

    return {"saturation": saturation, "sharpness": sharpness}


def evaluate_tiles(
    rgb: np.ndarray,
    tile_size: int = 512,
    stride: int = 512,
    downsample_factor: int = 4,
    min_saturation: float = 0.045,
    min_cell_fraction: float = 0.015,
    min_sharpness: float = 0.022,
) -> list[dict]:
    """Score all candidate tiles using 2D integral images and apply Pap-Tile thresholds."""
    h, w, _ = rgb.shape
    maps = compute_feature_maps(rgb, downsample_factor=downsample_factor)
    sat_map = maps["saturation"]
    sharp_map = maps["sharpness"]
    cell_mask = (sat_map >= min_saturation) & (sharp_map >= min_sharpness)

    sat_int = build_integral_image(sat_map)
    sharp_int = build_integral_image(sharp_map)
    cell_int = build_integral_image(cell_mask.astype(np.float64))

    records = []
    tile_id = 0
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            y0, y1 = y // downsample_factor, (y + tile_size) // downsample_factor
            x0, x1 = x // downsample_factor, (x + tile_size) // downsample_factor
            area = max((y1 - y0) * (x1 - x0), 1)

            mean_sat = box_sum(sat_int, y0, x0, y1, x1) / area
            mean_sharp = box_sum(sharp_int, y0, x0, y1, x1) / area
            cell_frac = box_sum(cell_int, y0, x0, y1, x1) / area

            keep = (
                (mean_sat >= min_saturation)
                and (cell_frac >= min_cell_fraction)
                and (mean_sharp >= min_sharpness)
            )
            if keep:
                status = "retained"
            elif mean_sat < min_saturation:
                status = "rejected_background"
            elif mean_sharp < min_sharpness:
                status = "rejected_blur"
            else:
                status = "rejected_low_cell_fraction"

            records.append({
                "tile_id": f"tile_{tile_id:04d}",
                "x": int(x),
                "y": int(y),
                "tile_size": int(tile_size),
                "mean_saturation": round(mean_sat, 5),
                "mean_sharpness": round(mean_sharp, 5),
                "cell_fraction": round(cell_frac, 5),
                "keep": bool(keep),
                "status": status,
            })
            tile_id += 1

    return records
