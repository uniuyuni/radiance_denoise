#!/usr/bin/env python
"""Color lab: does channel-decorrelated denoising preserve achromatic detail?

The pattern is achromatic (same in R, G, B); the noise is channel-independent.
So the pattern lives in luma (where decorrelation boosts its CNR by ~sqrt(3))
and the noise spreads into chroma. We measure luma pattern retention (higher =
better) and residual chroma noise (lower = better).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.filters import box_filter  # noqa: E402
from radiance_denoise.noise_model import NoiseModel  # noqa: E402
from radiance_denoise.synth import add_colored_noise  # noqa: E402
from separation_lab import A_TRUE, B_TRUE, lab_scene  # noqa: E402


def main():
    h = w = 256
    gray = lab_scene(h, w)
    clean = np.repeat(gray[:, :, None], 3, axis=2)  # achromatic RGB
    noisy = np.empty_like(clean)
    for c in range(3):
        noisy[:, :, c] = add_colored_noise(clean[:, :, c], A_TRUE, B_TRUE, corr_radius=1, seed=10 + c)
    model = NoiseModel(a=np.full(3, A_TRUE), b=np.full(3, B_TRUE))

    pat_sl = (slice(h // 6, h // 2), slice(int(w * 0.32), int(w * 0.68)))
    smooth_sl = (slice(h // 6, h // 2), slice(int(w * 0.04), int(w * 0.22)))

    def luma(x):
        return x[:, :, :3].mean(2)

    def hp(z):
        return z - box_filter(z, 3)

    def patret(x):
        a = hp(luma(x))[pat_sl].ravel()
        b = hp(luma(clean))[pat_sl].ravel()
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 else 0.0

    def psnr(x):
        mse = float(np.mean((x - clean) ** 2))
        return 10.0 * np.log10(float(clean.max()) ** 2 / (mse + 1e-20))

    def chroma_noise(x):
        ch = x - luma(x)[:, :, None]
        return float(ch[smooth_sl].std())

    methods = {
        "noisy": noisy,
        "colored per-channel": denoise(noisy, model=model, method="colored"),
        "colored DECORR": denoise(noisy, model=model, method="colored", decorrelate=True),
        "nlm per-channel": denoise(noisy, model=model, method="nlm", strength=0.6, search_radius=10),
        "nlm DECORR": denoise(noisy, model=model, method="nlm", strength=0.6, search_radius=10, decorrelate=True),
    }
    print(f"{'method':22s}{'PSNR':>7s}{'luma pat.ret':>14s}{'chroma noise':>14s}")
    for n, x in methods.items():
        print(f"{n:22s}{psnr(x):7.2f}{patret(x):14.3f}{chroma_noise(x):14.5f}")
    print("\nDECORR should raise luma pat.ret (achromatic detail kept) and cut chroma noise.")


if __name__ == "__main__":
    main()
