#!/usr/bin/env python
"""Adaptive comparison panel: noisy | adaptive@1.0 | fixed@1.0 | fixed@0.5."""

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


def panel(exr, out, patch=180, k=3):
    img = read_exr(DATA / exr)[:, :, :3].astype(np.float64)
    H, W, _ = img.shape
    y0, x0 = H // 2 - patch // 2, W // 2 - patch // 2
    sl = (slice(y0, y0 + patch), slice(x0, x0 + patch))
    pn = img[sl]
    scale = np.percentile(pn.mean(2), 99.5) + 1e-8
    variants = [
        ("noisy", pn),
        ("adaptive@1.0", denoise(img, strength=1.0, method="colored", adaptive=True)[sl]),
        ("fixed@1.0", denoise(img, strength=1.0, method="colored", adaptive=False)[sl]),
        ("fixed@0.5", denoise(img, strength=0.5, method="colored", adaptive=False)[sl]),
    ]
    cols = [upscale(tonemap(v, scale), k) for _, v in variants]
    write_png(OUT / out, hstack(cols))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    panel("dscf0009_crop512.exr", "cmp_dscf_adaptive.png")
    print("panel: [noisy | adaptive@1.0 | fixed@1.0 | fixed@0.5]")
