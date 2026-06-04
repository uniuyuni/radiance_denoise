#!/usr/bin/env python
"""Test 'method-noise feedback': restore the part of the residual that does NOT
look like the known noise (excess local power over sigma^2), to recover edges
and texture the base denoiser over-smoothed, without re-adding flat noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from radiance_denoise.denoise import denoise  # noqa: E402
from radiance_denoise.filters import box_filter  # noqa: E402
from radiance_denoise.noise_model import NoiseModel  # noqa: E402
from radiance_denoise.synth import add_colored_noise  # noqa: E402
from separation_lab import A_TRUE, B_TRUE, lab_scene  # noqa: E402


def feedback(noisy, base, a, b, radius=3, k=1.0):
    """Add back residual power exceeding the known noise variance sigma^2=a*I+b."""
    res = noisy - base
    sig2 = np.maximum(a * np.clip(base, 0, None) + b, 1e-12)  # expected noise variance
    rpow = box_filter(res * res, radius)                       # local residual power
    gain = np.maximum(0.0, 1.0 - k * sig2 / (rpow + 1e-12))    # 0 where residual==noise, ->1 at structure
    return base + gain * res


def main():
    h = w = 256
    clean = lab_scene(h, w)
    noisy = add_colored_noise(clean, A_TRUE, B_TRUE, corr_radius=1, seed=1)
    model = NoiseModel(a=np.array([A_TRUE]), b=np.array([B_TRUE]))
    base = denoise(noisy, model=model, method="colored", strength=0.5)

    pat_sl = (slice(h // 6, h // 2), slice(int(w * 0.32), int(w * 0.68)))
    smooth_sl = (slice(h // 6, h // 2), slice(int(w * 0.04), int(w * 0.22)))
    erows = slice(h // 8, h // 8 + h // 7)
    ecol = int(w * 0.78)

    def hp(z):
        return z - box_filter(z, 3)

    def psnr(x):
        return 10 * np.log10(float(clean.max()) ** 2 / (float(np.mean((x - clean) ** 2)) + 1e-20))

    def patret(x):
        a_, b_ = hp(x)[pat_sl].ravel(), hp(clean)[pat_sl].ravel()
        return float(np.corrcoef(a_, b_)[0, 1])

    def mottle(x):
        return float(np.sqrt(np.mean(box_filter(x - clean, 4)[smooth_sl] ** 2)))

    def flat(x):
        return float(hp(x)[smooth_sl].std())

    def edge(x):  # peak horizontal gradient across the box's left edge (sharper = higher)
        reg = x[erows, ecol - 4 : ecol + 4]
        return float(np.abs(np.diff(reg, axis=1)).max(axis=1).mean())

    variants = {
        "noisy": noisy,
        "base (colored@0.5)": base,
        "base+feedback k=1.0": feedback(noisy, base, A_TRUE, B_TRUE, radius=3, k=1.0),
        "base+feedback k=0.7": feedback(noisy, base, A_TRUE, B_TRUE, radius=3, k=0.7),
        "clean (ref)": clean,
    }
    print(f"{'variant':22s}{'PSNR':>7s}{'edge':>8s}{'pat.ret':>9s}{'mottle':>9s}{'flatN':>9s}")
    for n, x in variants.items():
        print(f"{n:22s}{psnr(x):7.2f}{edge(x):8.4f}{patret(x):9.3f}{mottle(x):9.5f}{flat(x):9.5f}")
    print("\nedge/pat.ret higher=better; mottle/flatN lower=better. feedback should raise")
    print("edge & pat.ret toward clean WITHOUT pushing flatN back up to noisy.")


if __name__ == "__main__":
    main()
