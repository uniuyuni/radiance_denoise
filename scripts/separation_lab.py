#!/usr/bin/env python
"""Objective lab for refining noise separation on a realistic synthetic.

Scene mirrors the hard real case: a dark smooth gradient + a faint repeating
pattern (brocade analog, low CNR) + a bright high-contrast box, with colored
signal-dependent noise matching the measured camera model. Ground truth is known,
so we score: PSNR (overall), pattern retention (corr of high-pass with the true
pattern, in the dark pattern band), gradient mottle (low-frequency error in a
smooth dark band -> lower is better), and flat noise left.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.filters import box_filter  # noqa: E402
from radiance_denoise.noise_model import NoiseModel  # noqa: E402
from radiance_denoise.synth import add_colored_noise  # noqa: E402

A_TRUE, B_TRUE = 0.0015, 0.003  # from the measured DSCF0009 model


def lab_scene(h=256, w=256):
    yy, xx = np.mgrid[0:h, 0:w] / float(max(h, w))
    grad = 0.05 + 0.40 * yy
    pat = 0.02 * np.sign(np.sin(2 * np.pi * xx * 26)) * np.sign(np.sin(2 * np.pi * yy * 26))
    pat_region = ((xx > 0.30) & (xx < 0.70)).astype(float)
    clean = grad + pat * pat_region
    clean[h // 8 : h // 8 + h // 7, int(w * 0.78) : int(w * 0.78) + w // 9] += 0.45
    return np.clip(clean, 0.02, None)


def main():
    h = w = 256
    clean = lab_scene(h, w)
    noisy = add_colored_noise(clean, A_TRUE, B_TRUE, corr_radius=1, seed=1)
    model = NoiseModel(a=np.array([A_TRUE]), b=np.array([B_TRUE]))

    pat_sl = (slice(h // 6, h // 2), slice(int(w * 0.32), int(w * 0.68)))   # dark pattern band
    smooth_sl = (slice(h // 6, h // 2), slice(int(w * 0.04), int(w * 0.22)))  # dark, no pattern

    def hp(z):
        return z - box_filter(z, 3)

    def psnr(x):
        mse = float(np.mean((x - clean) ** 2))
        return 10.0 * np.log10(float(clean.max()) ** 2 / (mse + 1e-20))

    def pattern_ret(x):
        a = hp(x)[pat_sl].ravel()
        b = hp(clean)[pat_sl].ravel()
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 else 0.0

    def mottle(x):
        return float(np.sqrt(np.mean(box_filter(x - clean, 4)[smooth_sl] ** 2)))

    def flat(x):
        return float(hp(x)[smooth_sl].std())

    methods = {
        "noisy": noisy,
        "colored floor=MAD": denoise(noisy, model=model, method="colored"),
        "colored floor=30%": denoise(noisy, model=model, method="colored", floor_pct=30),
        "colored floor=45%": denoise(noisy, model=model, method="colored", floor_pct=45),
        "nlm h0.6 s10": denoise(noisy, model=model, method="nlm", strength=0.6, search_radius=10),
    }

    print(f"scene {h}x{w}  noise a={A_TRUE} b={B_TRUE} colored(rho~0.6)")
    print(f"{'method':20s}{'PSNR':>7s}{'pat.retain':>12s}{'mottle':>10s}{'flatnoise':>11s}")
    print(f"{'(target)':20s}{'high':>7s}{'->1.0':>12s}{'low':>10s}{'low':>11s}")
    for name, x in methods.items():
        print(f"{name:20s}{psnr(x):7.2f}{pattern_ret(x):12.3f}{mottle(x):10.5f}{flat(x):11.5f}")
    print("\npat.retain = how much of the faint dark pattern survives (corr w/ truth)")
    print("mottle = low-frequency error on the smooth dark gradient (gradient destruction)")


if __name__ == "__main__":
    main()
