#!/usr/bin/env python
"""Validate denoising on real EXR data.

Measures, for each method, how much flat-region noise is removed (split by
dark/bright to expose signal-dependence) and how well edges are preserved.
A signal-dependent method (vst) should remove noise in BOTH dark and bright
regions while a fixed-strength baseline cannot do both at once.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise  # noqa: E402
from radiance_denoise.filters import guided_self  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from radiance_denoise.noise_model import _plane_removed_std  # noqa: E402

DEFAULT = str(Path(__file__).resolve().parents[1] / "data" / "dscf0009_crop512.exr")


def flat_noise_split(img, block=16, pct=0.1):
    """Low-percentile flat-block residual std, split into dark/bright halves."""
    if img.ndim == 2:
        img = img[:, :, None]
    dark, bright = [], []
    for c in range(img.shape[2]):
        z = img[:, :, c]
        h = z.shape[0] - z.shape[0] % block
        w = z.shape[1] - z.shape[1] % block
        bl = (
            z[:h, :w]
            .reshape(h // block, block, w // block, block)
            .transpose(0, 2, 1, 3)
            .reshape(-1, block, block)
        )
        mu, sd = _plane_removed_std(bl)
        thr = np.median(mu)
        d = sd[mu < thr]
        b = sd[mu >= thr]
        if d.size:
            dark.append(np.quantile(d, pct))
        if b.size:
            bright.append(np.quantile(b, pct))
    return float(np.mean(dark)), float(np.mean(bright))


def edge_retention(orig, den):
    def grad(x):
        if x.ndim == 3:
            x = x.mean(2)
        gx = np.zeros_like(x)
        gy = np.zeros_like(x)
        gx[:, 1:] = np.diff(x, axis=1)
        gy[1:, :] = np.diff(x, axis=0)
        return np.sqrt(gx * gx + gy * gy)

    go = grad(np.asarray(orig, np.float64))
    gd = grad(np.asarray(den, np.float64))
    mask = go >= np.quantile(go, 0.85)
    return float(gd[mask].sum() / (go[mask].sum() + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=DEFAULT)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()

    img = read_exr(args.path).astype(np.float64)
    H, W, C = img.shape
    cr = min(args.crop, H, W)
    y0, x0 = (H - cr) // 2, (W - cr) // 2
    img = img[y0 : y0 + cr, x0 : x0 + cr, :]
    print(f"{Path(args.path).name}  crop={img.shape}")

    model = estimate_noise(img)
    print("noise model var=a*I+b:")
    for c in range(C):
        a, b = float(model.a[c]), float(model.b[c])
        print(f"  ch{c}: a={a:.3e} b={b:.3e}  sigma@0.1={np.sqrt(max(a*0.1+b,0)):.4f} "
              f"sigma@1.0={np.sqrt(max(a*1.0+b,0)):.4f}")

    d0, b0 = flat_noise_split(img)
    print(f"\n{'method':16s} {'dark noise':>12s} {'bright noise':>14s} {'edge retain':>13s}")
    print(f"{'original':16s} {d0:12.5f} {b0:14.5f} {1.0:13.3f}")

    # fixed-strength baseline: one global eps (proxy for a naive denoiser)
    sig_mid = float(np.median([model.sigma(img[:, :, c], c).mean() for c in range(C)]))
    base = np.empty_like(img)
    for c in range(C):
        base[:, :, c] = guided_self(img[:, :, c], 2, eps=(args.strength * sig_mid) ** 2 + 1e-12)
    results = {"baseline_fixed": base}
    results["denoise L50/C50"] = denoise(img.astype(np.float32), luminance=50, color=50)
    results["denoise L30/C30"] = denoise(img.astype(np.float32), luminance=30, color=30)
    try:
        from radiance_denoise.native import HAVE_NATIVE, denoise_native, metal_available

        if HAVE_NATIVE:
            results["native cpu"] = denoise_native(img.astype(np.float32), device="cpu")
            if metal_available():
                results["native metal"] = denoise_native(img.astype(np.float32), device="metal")
    except Exception:
        pass

    for name, den in results.items():
        dd, bb = flat_noise_split(den)
        er = edge_retention(img, den)
        print(f"{name:16s} {dd:12.5f} {bb:14.5f} {er:13.3f}")

    print("\nlower noise = better removal; edge retain near 1.0 = edges preserved.")
    print("the perceptual denoise should cut noise in BOTH dark and bright; the")
    print("fixed baseline cannot. native cpu/metal must match the numpy denoise.")


if __name__ == "__main__":
    main()
