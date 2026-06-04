#!/usr/bin/env python
"""Demo: multi-frame stacking on a synthetic burst with random shifts + noise."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import stack  # noqa: E402
from radiance_denoise.noise_model import NoiseModel  # noqa: E402
from radiance_denoise.stacking import shift_image  # noqa: E402
from radiance_denoise.synth import add_colored_noise  # noqa: E402
from make_comparison import OUT, hstack, to_u8, upscale, write_png  # noqa: E402
from make_redesign_test import A, B, hard_scene  # noqa: E402

MAX_SHIFT = 4


def burst(clean, n):
    rng = np.random.default_rng(7)
    frames = []
    for i in range(n):
        dy = 0 if i == 0 else int(rng.integers(-MAX_SHIFT, MAX_SHIFT + 1))
        dx = 0 if i == 0 else int(rng.integers(-MAX_SHIFT, MAX_SHIFT + 1))
        shifted, _ = shift_image(clean, dy, dx)
        f = np.empty_like(shifted)
        for c in range(3):
            f[:, :, c] = add_colored_noise(shifted[:, :, c], A, B, corr_radius=1, seed=i * 3 + c)
        frames.append(f)
    return frames


def main():
    os.makedirs(OUT, exist_ok=True)
    h = w = 256
    clean = hard_scene(h, w)
    model = NoiseModel(a=np.full(3, A), b=np.full(3, B))
    frames = burst(clean, 16)

    crop = (slice(MAX_SHIFT + 2, h - MAX_SHIFT - 2), slice(MAX_SHIFT + 2, w - MAX_SHIFT - 2))

    def psnr(x):
        ref = clean[crop]
        mse = float(np.mean((x[crop] - ref) ** 2))
        return 10 * np.log10(float(ref.max()) ** 2 / (mse + 1e-20))

    print(f"{'N frames':>9s}{'PSNR(dB)':>10s}")
    results = {}
    for n in (1, 4, 8, 16):
        out = stack(frames[:n], model=model, align=True, post_denoise=True, strength=0.5)
        results[n] = out
        print(f"{n:>9d}{psnr(out):>10.2f}")

    def disp(x):
        v = x[crop][:, :, :3].mean(2)
        lo, hi = clean.min(), np.percentile(clean.mean(2), 99)
        g = upscale(to_u8(np.clip((v - lo) / (hi - lo), 0, 1)), 2)
        return np.repeat(g[:, :, None], 3, axis=2)

    panel = hstack([disp(frames[0]), disp(results[1]), disp(results[8]), disp(results[16]), disp(clean)])
    write_png(OUT / "cmp_stack.png", panel)
    print("\npanel: [1 noisy frame | denoise(1) | stack8 | stack16 | clean]")


if __name__ == "__main__":
    main()
