#!/usr/bin/env python
"""Quantitative denoiser comparison on synthetic ground truth.

Real images have no clean reference, so this builds a clean scene + known
signal-dependent noise (white and colored) and reports PSNR/MSE against ground
truth, plus the residual low-frequency noise energy (what a single-scale filter
leaves behind on colored noise). The 'colored' multiscale method should win on
colored noise while staying competitive on white.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise  # noqa: E402
from radiance_denoise.filters import box_filter, guided_self  # noqa: E402
from radiance_denoise.synth import add_colored_noise, smooth_scene  # noqa: E402


def psnr(x, ref):
    mse = float(np.mean((x - ref) ** 2))
    peak = float(ref.max())
    return 10.0 * np.log10(peak * peak / (mse + 1e-20))


def resid_lowfreq(den, clean):
    r = den - clean
    lo = box_filter(r, 4)
    return float(np.sqrt(np.mean(lo * lo)))


def main():
    clean = smooth_scene(384, 384)
    a, b = 0.02, 1e-4
    for corr, label in [(0, "white"), (1, "colored (rho~0.6)")]:
        noisy = add_colored_noise(clean, a, b, corr_radius=corr, seed=1)
        model = estimate_noise(noisy)
        sig = float(np.median(model.sigma(noisy, 0)))
        methods = {
            "baseline_fixed": guided_self(noisy, 2, eps=sig * sig + 1e-12),
            "vst": denoise(noisy, 1.0, model, "vst"),
            "tier0": denoise(noisy, 1.0, model, "tier0"),
            "colored": denoise(noisy, 1.0, model, "colored"),
        }
        print(f"\n=== noise: {label} ===  input PSNR={psnr(noisy, clean):.2f} dB")
        print(f"{'method':16s}{'PSNR(dB)':>10s}{'MSE':>12s}{'resid_lowfreq':>15s}")
        for name, d in methods.items():
            print(f"{name:16s}{psnr(d, clean):10.2f}{np.mean((d - clean) ** 2):12.2e}{resid_lowfreq(d, clean):15.5f}")
    print("\nhigher PSNR = better; small resid_lowfreq = correlated noise removed.")
    print("'colored' should win (PSNR + resid_lowfreq) on colored noise.")


if __name__ == "__main__":
    main()
