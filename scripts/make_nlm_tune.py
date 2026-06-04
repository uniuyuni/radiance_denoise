#!/usr/bin/env python
"""Test whether a wider-search, gentler NLM preserves the dark brocade."""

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
from make_dark_diag import lift  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    img = read_exr(DATA / "dscf0009_crop512.exr")[:, :, :3].astype(np.float64)
    reg = np.ascontiguousarray(img[0:320, 0:320])  # dark region (top-left), for speed
    sl = (slice(40, 200), slice(20, 180))
    pn = reg[sl]
    print("running NLM variants (wide search)...")
    n1 = denoise(reg, strength=0.5, method="nlm", search_radius=14)[sl]
    n2 = denoise(reg, strength=0.3, method="nlm", search_radius=14)[sl]
    col = denoise(reg, strength=1.0, method="colored")[sl]
    scale = np.percentile(pn.mean(2), 90) + 1e-8
    k = 3
    cols = [
        upscale(lift(pn, scale), k),
        upscale(lift(n1, scale), k),
        upscale(lift(n2, scale), k),
        upscale(lift(col, scale), k),
    ]
    write_png(OUT / "cmp_dscf_nlm_tune.png", hstack(cols))
    print("panel(shadow-lifted): [noisy | nlm h=0.5 s=14 | nlm h=0.3 s=14 | colored]")


if __name__ == "__main__":
    main()
