"""Shift-invariant à trous (undecimated) multiscale utilities.

An à trous decomposition splits an image into detail bands plus a base with no
decimation (so no resampling artifacts) and exact reconstruction. Used by the
perceptual denoiser to estimate the per-band noise std robustly (MAD).
"""

from __future__ import annotations

import numpy as np

from .filters import box_filter


def atrous_decompose(x: np.ndarray, levels: int, base_radius: int = 1):
    """Shift-invariant multiscale split. Returns (detail_bands, base).

    Exact reconstruction: ``x == sum(detail_bands) + base``.
    """
    x = np.asarray(x, dtype=np.float64)
    bands = []
    cur = x
    r = base_radius
    for _ in range(levels):
        smooth = box_filter(cur, r)
        bands.append(cur - smooth)
        cur = smooth
        r *= 2
    return bands, cur


def atrous_reconstruct(bands, base) -> np.ndarray:
    out = np.array(base, dtype=np.float64, copy=True)
    for w in bands:
        out += w
    return out


def _mad_std(w: np.ndarray) -> float:
    """Robust noise std via median absolute deviation (edges are sparse here)."""
    med = np.median(w)
    return float(1.4826 * np.median(np.abs(w - med)) + 1e-12)
