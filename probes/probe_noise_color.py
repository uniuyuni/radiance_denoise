#!/usr/bin/env python
"""Confirm whether the isolated sensor noise is white or colored.

Isolates noise from genuinely flat blocks (lowest plane-removed residual std),
then measures the spatial autocorrelation (lag-1 h/v/diag, lag-2) and the
cross-channel correlation of that residual. If all are ~0 the noise is white and
channel-independent, so isotropic VST + guided-filter denoising (and per-pixel
i.i.d. noise synthesis) is sufficient.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_denoise.io import read_exr  # noqa: E402

DEFAULT = str(Path(__file__).resolve().parents[1] / "data" / "dscf0009_crop512.exr")


def residual_blocks(z: np.ndarray, block: int):
    """Plane-removed residual blocks (the noise) plus per-block std and mean."""
    h = z.shape[0] - z.shape[0] % block
    w = z.shape[1] - z.shape[1] % block
    z = z[:h, :w]
    bl = (
        z.reshape(h // block, block, w // block, block)
        .transpose(0, 2, 1, 3)
        .reshape(-1, block, block)
        .astype(np.float64)
    )
    xs = np.arange(block) - (block - 1) / 2.0
    X, Y = np.meshgrid(xs, xs)
    Sxx = float((X * X).sum())
    Syy = float((Y * Y).sum())
    m = bl.mean(axis=(1, 2), keepdims=True)
    zc = bl - m
    Sxz = (zc * X).sum(axis=(1, 2), keepdims=True)
    Syz = (zc * Y).sum(axis=(1, 2), keepdims=True)
    resid = zc - (Sxz / Sxx) * X - (Syz / Syy) * Y
    std = resid.reshape(resid.shape[0], -1).std(axis=1)
    return resid, std, m.reshape(-1)


def pooled_lag_corr(R: np.ndarray, dy: int, dx: int) -> float:
    """Correlation at spatial lag (dy, dx), pooled within flat blocks."""
    B = R.shape[-1]
    a = R[:, 0 : B - dy if dy else B, 0 : B - dx if dx else B]
    b = R[:, dy : dy + a.shape[1], dx : dx + a.shape[2]]
    av, bv = a.ravel(), b.ravel()
    if av.std() == 0 or bv.std() == 0:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=DEFAULT)
    ap.add_argument("--crop", type=int, default=1024)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--flat-frac", type=float, default=0.05)
    args = ap.parse_args()

    img = read_exr(args.path)
    H, W, C = img.shape
    cr = min(args.crop, H, W)
    y0, x0 = (H - cr) // 2, (W - cr) // 2
    img = img[y0 : y0 + cr, x0 : x0 + cr, :]
    print(f"{Path(args.path).name}  crop={img.shape}  block={args.block}")

    resids = []
    stds = []
    for c in range(min(C, 3)):
        r, sd, _ = residual_blocks(img[:, :, c], args.block)
        resids.append(r)
        stds.append(sd)
    stds = np.array(stds)  # (C, Nblocks)
    flat_score = stds.max(axis=0)  # flat in ALL channels
    k = max(8, int(len(flat_score) * args.flat_frac))
    flat_idx = np.argsort(flat_score)[:k]
    print(f"flat blocks used: {k}/{len(flat_score)} (noise-dominated)")

    print("\nspatial autocorrelation of isolated noise (|r|<~0.1 => white):")
    for c in range(len(resids)):
        Rf = resids[c][flat_idx]
        h = pooled_lag_corr(Rf, 0, 1)
        v = pooled_lag_corr(Rf, 1, 0)
        d = pooled_lag_corr(Rf, 1, 1)
        h2 = pooled_lag_corr(Rf, 0, 2)
        v2 = pooled_lag_corr(Rf, 2, 0)
        print(f"  ch{c}: lag-h={h:+.3f} lag-v={v:+.3f} diag={d:+.3f} lag2-h={h2:+.3f} lag2-v={v2:+.3f}")

    if len(resids) >= 2:
        print("\ncross-channel correlation of isolated noise (|r|<~0.1 => independent):")
        flat = [resids[c][flat_idx].reshape(-1) for c in range(len(resids))]
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                r = float(np.corrcoef(flat[i], flat[j])[0, 1])
                print(f"  ch{i}-ch{j}: r={r:+.3f}")

    # verdict
    maxlag = max(
        abs(pooled_lag_corr(resids[c][flat_idx], dy, dx))
        for c in range(len(resids))
        for dy, dx in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]
    )
    print(f"\nmax |spatial lag corr| = {maxlag:.3f} -> "
          + ("WHITE (isotropic VST+guided is enough)" if maxlag < 0.1 else "COLORED (add noise-shaping)"))


if __name__ == "__main__":
    main()
