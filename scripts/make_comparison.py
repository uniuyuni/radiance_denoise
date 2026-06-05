#!/usr/bin/env python
"""Shared helpers for visual comparison panels (HDR tone-mapped to PNG).

Pure utilities imported by the verify/benchmark scripts (no denoising logic here).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import OpenImageIO as oiio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data"


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def tonemap(rgb, scale):
    return to_u8((np.clip(rgb / scale, 0, 1)) ** (1 / 2.2))


def gray3(x):
    x = np.asarray(x)
    if x.ndim == 2:
        x = np.repeat(x[:, :, None], 3, axis=2)
    return x[:, :, :3]


def upscale(u8, k=3):
    return np.repeat(np.repeat(u8, k, axis=0), k, axis=1)


def resid_u8(noisy, den, sigma_mult=6.0):
    r = gray3(noisy).astype(np.float64) - gray3(den).astype(np.float64)
    s = r.std() + 1e-8
    return to_u8(0.5 + r / (sigma_mult * s))


def hstack(imgs, sep=8):
    h = imgs[0].shape[0]
    bar = np.full((h, sep, 3), 255, np.uint8)
    parts = []
    for i, im in enumerate(imgs):
        parts.append(im)
        if i < len(imgs) - 1:
            parts.append(bar)
    return np.concatenate(parts, axis=1)


def write_png(path, u8):
    u8 = np.ascontiguousarray(u8)
    if u8.ndim == 2:
        u8 = u8[:, :, None]
    h, w, c = u8.shape
    out = oiio.ImageOutput.create(str(path))
    out.open(str(path), oiio.ImageSpec(w, h, c, oiio.UINT8))
    out.write_image(u8)
    out.close()
    print("wrote", path)
