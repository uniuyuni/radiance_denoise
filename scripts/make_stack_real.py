#!/usr/bin/env python
"""Stacking on REAL DSCF content with a realistic simulated burst.

We have only one real frame, so: derive a pseudo-clean structure C by denoising
the real crop, then synthesize a burst = C + realistic noise (measured model,
colored, channel-independent) + random shifts. Stack and compare to C. This shows
the stacking gain on real image content with realistic noise.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise, estimate_noise, stack  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from radiance_denoise.stacking import shift_image  # noqa: E402
from radiance_denoise.synth import add_colored_noise  # noqa: E402
from make_comparison import DATA, OUT, hstack, tonemap, write_png  # noqa: E402

MAXSH = 3


def main():
    os.makedirs(OUT, exist_ok=True)
    R = read_exr(DATA / "dscf0009_crop512.exr")[:, :, :3].astype(np.float64)
    model = estimate_noise(R)
    C = denoise(R, model=model, method="colored", strength=1.0, decorrelate=True)  # pseudo-clean

    rng = np.random.default_rng(5)
    frames = []
    for i in range(16):
        dy = 0 if i == 0 else int(rng.integers(-MAXSH, MAXSH + 1))
        dx = 0 if i == 0 else int(rng.integers(-MAXSH, MAXSH + 1))
        Cs, _ = shift_image(C, dy, dx)
        f = np.empty_like(Cs)
        for c in range(3):
            f[:, :, c] = add_colored_noise(Cs[:, :, c], float(model.a[c]), float(model.b[c]),
                                           corr_radius=1, seed=i * 3 + c)
        frames.append(f)

    single = frames[0]
    dn1 = denoise(single, model=model, method="colored", strength=0.5, decorrelate=True)
    s8 = stack(frames[:8], model=model, strength=0.5)
    s16 = stack(frames[:16], model=model, strength=0.5)

    crop = (slice(MAXSH + 2, R.shape[0] - MAXSH - 2), slice(MAXSH + 2, R.shape[1] - MAXSH - 2))

    def psnr(x):
        ref = C[crop]
        mse = float(np.mean((x[crop] - ref) ** 2))
        return 10 * np.log10(float(ref.max()) ** 2 / (mse + 1e-20))

    print(f"{'variant':14s}{'PSNR vs C':>11s}")
    for n, x in [("single", single), ("denoise(1)", dn1), ("stack8", s8), ("stack16", s16)]:
        print(f"{n:14s}{psnr(x):>11.2f}")

    scale = np.percentile(C[crop].mean(2), 99.5) + 1e-8
    panel = hstack([tonemap(x[crop], scale) for x in (single, dn1, s8, s16, C)])
    write_png(OUT / "cmp_stack_real.png", panel)
    print("\npanel: [single noisy | denoise(1) | stack8 | stack16 | C (pseudo-clean ref)]")


if __name__ == "__main__":
    main()
