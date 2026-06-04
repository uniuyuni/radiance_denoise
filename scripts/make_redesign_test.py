#!/usr/bin/env python
"""Test two redesign ideas on a scene that reproduces the hard case (dark soft
edge + faint texture + channel-independent colored noise, with ground truth):

  (A) cross-channel coherence restore -- the user's "combine smoothing with noise
      extraction": the noise is channel-independent, so the channel-CORRELATED
      part of the residual is removed achromatic signal -> add it back.
  (B) multi-frame stacking -- average N aligned frames; CNR rises ~sqrt(N), so
      sub-noise shadow detail becomes separable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise import denoise  # noqa: E402
from radiance_denoise.filters import box_filter  # noqa: E402
from radiance_denoise.noise_model import NoiseModel  # noqa: E402
from radiance_denoise.synth import add_colored_noise  # noqa: E402
from make_comparison import OUT, hstack, to_u8, upscale, write_png  # noqa: E402

A, B = 0.0015, 0.003


def hard_scene(h=256, w=256):
    yy, xx = np.mgrid[0:h, 0:w] / float(max(h, w))
    base = 0.06 + 0.04 * yy
    edge = 0.05 / (1.0 + np.exp(-(xx - 0.5) * 30.0))           # soft low-contrast step
    tex = 0.015 * np.sign(np.sin(2 * np.pi * xx * 40)) * np.sign(np.sin(2 * np.pi * yy * 40))
    texmask = (xx < 0.42).astype(float)
    gray = np.clip(base + edge + tex * texmask, 0.02, None)
    return np.repeat(gray[:, :, None], 3, axis=2)              # achromatic


def cc_restore(noisy, base, radius=4, k=1.0):
    r = noisy - base
    R, G, Bc = r[:, :, 0], r[:, :, 1], r[:, :, 2]
    cov = (box_filter(R * G, radius) + box_filter(R * Bc, radius) + box_filter(G * Bc, radius)) / 3.0
    pwr = (box_filter(R * R, radius) + box_filter(G * G, radius) + box_filter(Bc * Bc, radius)) / 3.0
    gain = np.clip(k * cov / (pwr + 1e-12), 0.0, 1.0)          # channel-correlated fraction = signal
    return base + gain[:, :, None] * r


def main():
    os.makedirs(OUT, exist_ok=True)
    h = w = 256
    clean = hard_scene(h, w)
    model = NoiseModel(a=np.full(3, A), b=np.full(3, B))

    def one_frame(seed):
        f = np.empty_like(clean)
        for c in range(3):
            f[:, :, c] = add_colored_noise(clean[:, :, c], A, B, corr_radius=1, seed=seed * 3 + c)
        return f

    noisy = one_frame(1)
    base = denoise(noisy, model=model, method="colored", strength=0.5)
    cc = cc_restore(noisy, base)
    stack4 = np.mean([one_frame(s) for s in range(4)], axis=0)
    stack16 = np.mean([one_frame(s) for s in range(16)], axis=0)
    stack16_dn = denoise(stack16, model=NoiseModel(a=np.full(3, A / 16), b=np.full(3, B / 16)),
                         method="colored", strength=0.5)

    lum = lambda x: x[:, :, :3].mean(2)
    hp = lambda z: z - box_filter(z, 3)
    tex_sl = (slice(h // 4, 3 * h // 4), slice(int(w * 0.06), int(w * 0.36)))
    flat_sl = (slice(h // 4, 3 * h // 4), slice(int(w * 0.62), int(w * 0.92)))
    erow = h // 2

    def psnr(x):
        return 10 * np.log10(float(clean.max()) ** 2 / (float(np.mean((x - clean) ** 2)) + 1e-20))

    def edge(x):  # rise of the soft step across x=0.5 in luma
        line = lum(x)[erow]
        return float(line[int(w * 0.60)] - line[int(w * 0.40)])

    def texret(x):
        a_, b_ = hp(lum(x))[tex_sl].ravel(), hp(lum(clean))[tex_sl].ravel()
        return float(np.corrcoef(a_, b_)[0, 1])

    def chroma(x):
        return float((x - lum(x)[:, :, None])[flat_sl].std())

    def flatn(x):
        return float(hp(lum(x))[flat_sl].std())

    print(f"clean edge rise = {edge(clean):.4f}")
    print(f"{'variant':18s}{'PSNR':>7s}{'edge':>8s}{'texret':>8s}{'chroma':>9s}{'flatN':>9s}")
    rows = {"noisy": noisy, "base@0.5": base, "base+cc_restore": cc,
            "stack4": stack4, "stack16": stack16, "stack16+dn": stack16_dn}
    for n, x in rows.items():
        print(f"{n:18s}{psnr(x):7.2f}{edge(x):8.4f}{texret(x):8.3f}{chroma(x):9.5f}{flatn(x):9.5f}")

    # visual (zoomed texture+edge crop), normalized to clean range
    def disp(x):
        sl = (slice(h // 4, 3 * h // 4), slice(0, w))
        v = lum(x)[sl]
        lo, hi = clean.min(), np.percentile(lum(clean), 99)
        g = upscale(to_u8(np.clip((v - lo) / (hi - lo), 0, 1)), 2)
        return np.repeat(g[:, :, None], 3, axis=2)

    write_png(OUT / "cmp_redesign.png", hstack([disp(noisy), disp(base), disp(cc), disp(stack16_dn), disp(clean)]))
    print("\npanel: [noisy | base@0.5 | base+cc_restore | stack16+dn | clean]")


if __name__ == "__main__":
    main()
