#!/usr/bin/env python
"""Normal-exposure (not shadow-lifted) before/after, to judge real appearance."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from make_comparison import DATA, OUT, hstack, tonemap, write_png  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, tag in [("dscf0009_crop512.exr", "dscf"), ("puresky_crop512.exr", "puresky")]:
        img = read_exr(DATA / name)[:, :, :3].astype(np.float64)
        den = denoise(img, method="colored", strength=0.5, decorrelate=True)
        scale = np.percentile(img.mean(2), 99.5) + 1e-8
        write_png(OUT / f"cmp_{tag}_normal.png", hstack([tonemap(img, scale), tonemap(den, scale)]))
    print("normal-exposure panels: [noisy | denoised @0.5]")


if __name__ == "__main__":
    main()
