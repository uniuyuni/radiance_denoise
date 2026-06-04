#!/usr/bin/env python
"""Zoomed crop comparison at a moderate (not extreme) exposure."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from make_comparison import DATA, OUT, hstack, tonemap, upscale, write_png  # noqa: E402
from make_dark_diag import darkest_patch  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    img = read_exr(DATA / "dscf0009_crop512.exr")[:, :, :3].astype(np.float64)
    ps = 160
    y0, x0 = darkest_patch(img.mean(2), ps)
    sl = (slice(y0, y0 + ps), slice(x0, x0 + ps))
    pn = img[sl]
    d5 = denoise(img, method="colored", strength=0.5, decorrelate=True)[sl]
    d3 = denoise(img, method="colored", strength=0.3, decorrelate=True)[sl]
    scale = np.percentile(pn.mean(2), 99) + 1e-8  # moderate lift (was p90 = extreme)
    k = 3
    cols = [upscale(tonemap(x, scale), k) for x in (pn, d5, d3)]
    write_png(OUT / "cmp_dscf_crop_normal.png", hstack(cols))
    print("zoomed crop, moderate exposure: [noisy | denoised @0.5 | denoised @0.3]")


if __name__ == "__main__":
    main()
