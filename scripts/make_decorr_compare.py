#!/usr/bin/env python
"""Per-channel vs channel-decorrelated denoising on the darkest real patch."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from make_comparison import DATA, OUT, hstack, upscale, write_png  # noqa: E402
from make_dark_diag import darkest_patch, lift  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    img = read_exr(DATA / "dscf0009_crop512.exr")[:, :, :3].astype(np.float64)
    ps = 160
    y0, x0 = darkest_patch(img.mean(2), ps)
    sl = (slice(y0, y0 + ps), slice(x0, x0 + ps))
    pn = img[sl]
    pc = denoise(img, method="colored", decorrelate=False)[sl]
    dc = denoise(img, method="colored", decorrelate=True)[sl]
    scale = np.percentile(pn.mean(2), 90) + 1e-8
    k = 3
    cols = [upscale(lift(pn, scale), k), upscale(lift(pc, scale), k), upscale(lift(dc, scale), k)]
    write_png(OUT / "cmp_dscf_decorr.png", hstack(cols))
    print("panel(shadow-lifted): [noisy | per-channel | DECORR]")


if __name__ == "__main__":
    main()
