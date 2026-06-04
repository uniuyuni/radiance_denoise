#!/usr/bin/env python
"""Strength comparison panel: noisy | denoised@s1 | denoised@s2 | removed@s2."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (make_comparison)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from make_comparison import DATA, OUT, hstack, resid_u8, tonemap, upscale, write_png  # noqa: E402


def panel(exr, out, patch=180, k=3, strengths=(1.0, 0.5)):
    img = read_exr(DATA / exr)[:, :, :3].astype(np.float64)
    H, W, _ = img.shape
    y0, x0 = H // 2 - patch // 2, W // 2 - patch // 2
    pn = img[y0 : y0 + patch, x0 : x0 + patch]
    scale = np.percentile(pn.mean(2), 99.5) + 1e-8
    cols = [upscale(tonemap(pn, scale), k)]
    last = None
    for s in strengths:
        den = denoise(img, strength=s, method="colored")[y0 : y0 + patch, x0 : x0 + patch]
        cols.append(upscale(tonemap(den, scale), k))
        last = den
    cols.append(upscale(resid_u8(pn, last), k))
    write_png(OUT / out, hstack(cols))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    panel("dscf0009_crop512.exr", "cmp_dscf_strength.png")
    print("panel: [noisy | denoised@1.0 | denoised@0.5 | removed-noise@0.5]")
