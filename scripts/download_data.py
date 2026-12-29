#!/usr/bin/env python3
"""Prepare public microscopy verification slide and verify SHA-256 checksums."""

import hashlib
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage import data

ROOT = Path(__file__).resolve().parent.parent
CHECKSUMS_FILE = ROOT / "metadata" / "checksums.sha256"
RAW_SLIDE_REL = "data/raw/public_cytology_slide.png"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums() -> dict[str, str]:
    if not CHECKSUMS_FILE.exists():
        return {}
    expected = {}
    for line in CHECKSUMS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, relpath = line.split(None, 1)
        expected[relpath.strip()] = digest.strip()
    return expected


def build_public_slide(dest: Path) -> None:
    """Build a deterministic 2048x2048 RGB verification slide (4x4 grid of 512x512 tiles)."""
    rng = np.random.default_rng(42)
    base_tile = data.immunohistochemistry()  # 512x512x3 RGB microscopy tissue image
    tile_h, tile_w, _ = base_tile.shape

    blank_tile = np.clip(
        246 + rng.integers(-3, 4, size=(tile_h, tile_w, 3)), 0, 255
    ).astype(np.uint8)

    blurred_tile = np.stack(
        [gaussian_filter(base_tile[:, :, c], sigma=9.0) for c in range(3)], axis=-1
    ).astype(np.uint8)

    # Faint/thin-cell tile: blend stained tissue with bright glass background
    faint_tile = np.clip(
        0.35 * base_tile.astype(np.float32) + 0.65 * 245.0, 0, 255
    ).astype(np.uint8)

    # 4x4 layout: 7 sharp tissue, 3 faint thin-cell, 3 blurred, 3 blank glass
    layout = [
        [base_tile, np.rot90(base_tile, 1), faint_tile, blank_tile],
        [np.rot90(base_tile, 2), blurred_tile, base_tile, faint_tile],
        [blank_tile, np.flipud(base_tile), np.fliplr(base_tile), blurred_tile],
        [faint_tile, blurred_tile, np.rot90(base_tile, 3), blank_tile],
    ]

    canvas = np.vstack([np.hstack(row) for row in layout])
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(dest, format="PNG", compress_level=6)


def main() -> None:
    expected_checksums = load_checksums()
    dest = ROOT / RAW_SLIDE_REL

    if not dest.exists():
        print(f"Generating public verification slide -> {RAW_SLIDE_REL}")
        build_public_slide(dest)
    else:
        print(f"Found existing {RAW_SLIDE_REL}")

    actual = sha256_file(dest)
    if RAW_SLIDE_REL in expected_checksums:
        if actual != expected_checksums[RAW_SLIDE_REL]:
            sys.exit(
                f"Checksum mismatch for {RAW_SLIDE_REL}!\n"
                f"  Expected: {expected_checksums[RAW_SLIDE_REL]}\n"
                f"  Actual:   {actual}"
            )
        print(f"OK (SHA-256 verified): {RAW_SLIDE_REL}")
    else:
        print(f"SHA-256 ({RAW_SLIDE_REL}): {actual}")


if __name__ == "__main__":
    main()
