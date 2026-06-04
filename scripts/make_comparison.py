#!/usr/bin/env python
"""Render visual before/after denoising panels (HDR tone-mapped to PNG).

Panels: noisy | denoised | removed-noise (amplified). Plus a synthetic
ground-truth panel: clean | noisy | denoised | removed-noise.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from radiance_denoise.synth import add_colored_noise, smooth_scene  # noqa: E402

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


def real_panel(exr_name, out_name, patch=160, k=3, strength=1.0):
    img = read_exr(DATA / exr_name)[:, :, :3].astype(np.float64)
    den = denoise(img, strength=strength, method="colored")
    H, W, _ = img.shape
    y0, x0 = H // 2 - patch // 2, W // 2 - patch // 2
    pn = img[y0 : y0 + patch, x0 : x0 + patch]
    pd = den[y0 : y0 + patch, x0 : x0 + patch]
    scale = np.percentile(pn.mean(2), 99.5) + 1e-8
    panel = hstack([upscale(tonemap(pn, scale), k), upscale(tonemap(pd, scale), k), upscale(resid_u8(pn, pd), k)])
    write_png(OUT / out_name, panel)


def synth_panel(out_name, k=2, strength=1.0):
    clean = smooth_scene(220, 220)
    noisy = add_colored_noise(clean, 0.02, 1e-4, corr_radius=1, seed=1)
    den = denoise(noisy, strength=strength, method="colored")
    scale = np.percentile(clean, 99.5) + 1e-8
    panel = hstack([
        upscale(tonemap(gray3(clean), scale), k),
        upscale(tonemap(gray3(noisy), scale), k),
        upscale(tonemap(gray3(den), scale), k),
        upscale(resid_u8(noisy, den, sigma_mult=5.0), k),
    ])
    write_png(OUT / out_name, panel)


def main():
    os.makedirs(OUT, exist_ok=True)
    real_panel("dscf0009_crop512.exr", "cmp_dscf.png")
    real_panel("puresky_crop512.exr", "cmp_puresky.png")
    synth_panel("cmp_synthetic.png")
    print("\npanels: [noisy | denoised | removed-noise]  (synthetic adds clean first)")


if __name__ == "__main__":
    main()
