"""Lightweight non-local means (NLM) denoising.

Unlike local filters, NLM removes noise by averaging pixels whose surrounding
patches are similar. This preserves smooth gradients (smooth patches match smooth
patches) AND repeating detail (e.g. fabric/brocade patches match each other),
avoiding the local-method ambiguity where shadow noise and faint detail overlap
in scale and you can only trade smear for mottle.

Fast formulation: for each candidate offset in the search window, the per-pixel
patch distance is a box filter of the squared shifted difference (an integral-
image trick), so the whole pass is O(N * search_window) instead of
O(N * search_window * patch). Run in the VST domain (unit-variance noise) so a
single filtering parameter ``h`` works across the whole brightness range.
"""

from __future__ import annotations

import numpy as np

from .filters import box_filter


def _shift(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """x shifted by (dy, dx) with border replication (out[i,j] = x[i+dy, j+dx])."""
    h, w = x.shape
    yi = np.clip(np.arange(h) + dy, 0, h - 1)
    xi = np.clip(np.arange(w) + dx, 0, w - 1)
    return x[yi][:, xi]


def nlm_denoise_channel(
    d: np.ndarray,
    h: float = 1.0,
    patch_radius: int = 2,
    search_radius: int = 5,
    noise_var: float = 1.0,
) -> np.ndarray:
    """Non-local means on one (VST-domain) channel.

    Parameters
    ----------
    d : input channel (VST domain; noise ~ unit variance).
    h : filtering strength (larger = more averaging / smoother).
    patch_radius : half-size of the comparison patch.
    search_radius : half-size of the search window.
    noise_var : per-sample noise variance in this domain (1.0 after VST). Used to
        offset the patch distance so matching patches get full weight.
    """
    d = np.asarray(d, dtype=np.float64)
    acc = np.zeros_like(d)
    wsum = np.zeros_like(d)
    h2 = float(h) * float(h) + 1e-12
    floor = 2.0 * float(noise_var)  # expected patch distance between two noise-only patches
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            sh = _shift(d, dy, dx)
            dist = box_filter((d - sh) ** 2, patch_radius)  # mean squared patch difference
            w = np.exp(-np.maximum(dist - floor, 0.0) / h2)
            acc += w * sh
            wsum += w
    return acc / np.maximum(wsum, 1e-12)
