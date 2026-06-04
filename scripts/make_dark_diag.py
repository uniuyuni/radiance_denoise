#!/usr/bin/env python
"""Diagnose dark-region artifacts: find the darkest patch and shadow-lift it."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from make_comparison import DATA, OUT, hstack, resid_u8, to_u8, upscale, write_png  # noqa: E402


def darkest_patch(lum, ps, step=40):
    H, W = lum.shape
    best = None
    for y in range(0, H - ps + 1, step):
        for x in range(0, W - ps + 1, step):
            m = float(lum[y : y + ps, x : x + ps].mean())
            if best is None or m < best[0]:
                best = (m, y, x)
    return best[1], best[2]


def lift(rgb, scale):
    return to_u8((np.clip(rgb / scale, 0, 1)) ** (1 / 2.2))


def main():
    os.makedirs(OUT, exist_ok=True)
    img = read_exr(DATA / "dscf0009_crop512.exr")[:, :, :3].astype(np.float64)
    ps = 160
    y0, x0 = darkest_patch(img.mean(2), ps)
    sl = (slice(y0, y0 + ps), slice(x0, x0 + ps))
    pn = img[sl]
    da = denoise(img, strength=1.0, method="colored", shadow_floor=0.3)[sl]  # gentle shadows
    db = denoise(img, strength=1.0, method="colored", shadow_floor=1.0)[sl]  # uniform
    # shadow-lift so dark structure is visible (scale to ~90th pct of the dark patch)
    scale = np.percentile(pn.mean(2), 90) + 1e-8
    print(f"dark patch at ({y0},{x0}) mean={pn.mean():.4f} max={pn.max():.4f} lift_scale={scale:.4f}")
    k = 3
    cols = [
        upscale(lift(pn, scale), k),
        upscale(lift(da, scale), k),
        upscale(lift(db, scale), k),
        upscale(resid_u8(pn, da, sigma_mult=5.0), k),
    ]
    write_png(OUT / "cmp_dscf_dark.png", hstack(cols))
    print("panel(shadow-lifted): [noisy | gentle-shadows(0.3) | uniform(1.0) | removed@gentle]")


if __name__ == "__main__":
    main()
