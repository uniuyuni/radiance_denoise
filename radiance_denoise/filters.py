"""Edge-preserving filters used as the cheap denoising backbone.

The guided filter (He, Sun & Tang, 2010) is an O(N) edge-preserving smoother:
linear-time regardless of window size, no iterations, and trivially portable to
C++ later. In the VST domain (unit-variance noise) its regularization epsilon is
just the squared smoothing strength.
"""

from __future__ import annotations

import numpy as np


def box_filter(x: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2*radius+1)^2 window, border-normalized. O(N) integral image."""
    x = np.asarray(x, dtype=np.float64)
    H, W = x.shape
    r = int(radius)
    cum = np.cumsum(np.cumsum(x, axis=0), axis=1)
    cum = np.pad(cum, ((1, 0), (1, 0)))  # cum[i, j] = sum of x[:i, :j]

    ys = np.arange(H)
    xs = np.arange(W)
    y0 = np.clip(ys - r, 0, H)
    y1 = np.clip(ys + r + 1, 0, H)
    x0 = np.clip(xs - r, 0, W)
    x1 = np.clip(xs + r + 1, 0, W)

    s = (
        cum[np.ix_(y1, x1)]
        - cum[np.ix_(y0, x1)]
        - cum[np.ix_(y1, x0)]
        + cum[np.ix_(y0, x0)]
    )
    cnt = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return s / cnt


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Guided filter: edge-preserving smoothing of ``src`` guided by ``guide``."""
    guide = np.asarray(guide, dtype=np.float64)
    src = np.asarray(src, dtype=np.float64)
    mean_i = box_filter(guide, radius)
    mean_p = box_filter(src, radius)
    corr_i = box_filter(guide * guide, radius)
    corr_ip = box_filter(guide * src, radius)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = box_filter(a, radius)
    mean_b = box_filter(b, radius)
    return mean_a * guide + mean_b


def guided_self(img: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Self-guided filter (guide == src), the usual edge-preserving denoise mode."""
    return guided_filter(img, img, radius, eps)
