#!/usr/bin/env python
"""Test the hypothesis that the blind noise model over-estimates shadow noise.

If the read-noise term b is inflated (texture leaking into the 'flat' blocks),
the VST/denoiser treats deep shadows as noisier than they are and over-removes.
Compare the default estimate, a flattest-block estimate, and a manually reduced
b -- denoised at the same strength -- on the darkest patch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.io import read_exr  # noqa: E402
from radiance_denoise.noise_model import NoiseModel, estimate_noise  # noqa: E402
from make_comparison import DATA, OUT, hstack, upscale, write_png  # noqa: E402
from make_dark_diag import darkest_patch, lift  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    img = read_exr(DATA / "dscf0009_crop512.exr")[:, :, :3].astype(np.float64)
    m_def = estimate_noise(img)                       # default flat_percentile=0.15
    m_lo = estimate_noise(img, flat_percentile=0.02)  # flattest blocks -> lower floor
    m_q = NoiseModel(a=m_def.a.copy(), b=m_def.b * 0.2)

    ps = 160
    y0, x0 = darkest_patch(img.mean(2), ps)
    sl = (slice(y0, y0 + ps), slice(x0, x0 + ps))
    I0 = float(img[sl].mean())
    print(f"dark patch mean I = {I0:.4f}")
    print(f"default  b = {np.round(m_def.b, 5)}  sigma@dark = {np.sqrt(m_def.a[0]*I0+m_def.b[0]):.4f}")
    print(f"low-pct  b = {np.round(m_lo.b, 5)}  sigma@dark = {np.sqrt(m_lo.a[0]*I0+m_lo.b[0]):.4f}")
    print(f"b*0.2    b = {np.round(m_q.b, 5)}  sigma@dark = {np.sqrt(m_q.a[0]*I0+m_q.b[0]):.4f}")

    pn = img[sl]
    scale = np.percentile(pn.mean(2), 90) + 1e-8
    k = 3
    d1 = denoise(img, model=m_def, strength=0.5, decorrelate=True)[sl]
    d2 = denoise(img, model=m_lo, strength=0.5, decorrelate=True)[sl]
    d3 = denoise(img, model=m_q, strength=0.5, decorrelate=True)[sl]
    cols = [upscale(lift(x, scale), k) for x in (pn, d1, d2, d3)]
    write_png(OUT / "cmp_dscf_noisefloor.png", hstack(cols))
    print("panel(shadow-lifted): [noisy | default-b @0.5 | low-pct-b @0.5 | b*0.2 @0.5]")


if __name__ == "__main__":
    main()
