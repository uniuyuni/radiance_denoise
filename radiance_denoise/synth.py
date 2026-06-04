"""Synthetic noise generation for ground-truth evaluation.

Real images have no clean reference, so denoiser quality on real data is hard to
quantify (the "flat-region noise" metric is contaminated by signal). These
helpers build a clean signal plus a known signal-dependent, optionally spatially
correlated (colored) Poisson-Gaussian noise, so MSE/PSNR against ground truth is
meaningful.
"""

from __future__ import annotations

import numpy as np

from .filters import box_filter


def add_colored_noise(
    clean: np.ndarray,
    a: float,
    b: float,
    corr_radius: int = 1,
    seed: int | None = 0,
) -> np.ndarray:
    """Add signal-dependent noise with std sqrt(a*I+b), spatially correlated.

    ``corr_radius`` controls the spatial correlation length: 0 = white,
    1 (a 3x3 box) gives lag-1 correlation ~0.67 (close to the measured ~0.6).
    Output is clipped to non-negative (radiance).
    """
    rng = np.random.default_rng(seed)
    clean = np.asarray(clean, dtype=np.float64)
    squeeze = clean.ndim == 2
    if squeeze:
        clean = clean[:, :, None]
    out = np.empty_like(clean)
    for c in range(clean.shape[2]):
        sigma = np.sqrt(np.clip(a * clean[:, :, c] + b, 0.0, None))
        w = rng.standard_normal(clean.shape[:2])
        if corr_radius > 0:
            w = box_filter(w, corr_radius)
            w = w / (w.std() + 1e-12)  # renormalize to ~unit variance
        out[:, :, c] = clean[:, :, c] + sigma * w
    out = np.clip(out, 0.0, None)
    return out[:, :, 0] if squeeze else out


def smooth_scene(h: int = 256, w: int = 256, seed: int = 0) -> np.ndarray:
    """A smooth HDR-ish grayscale scene with a few hard edges, in [~0.05, ~1.0]."""
    yy, xx = np.mgrid[0:h, 0:w] / float(max(h, w))
    base = 0.2 + 0.5 * xx + 0.15 * np.sin(2 * np.pi * yy * 1.5)
    # a couple of hard edges (boxes) to test edge preservation
    base[h // 5 : h // 5 + h // 6, w // 4 : w // 4 + w // 5] += 0.35
    base[3 * h // 5 : 3 * h // 5 + h // 4, 3 * w // 5 : 3 * w // 5 + w // 4] -= 0.15
    return np.clip(base, 0.02, None).astype(np.float64)


def textured_scene(h: int = 256, w: int = 256) -> np.ndarray:
    """Flat-ish left half + fine high-frequency texture in the right half.

    Used to check that adaptive denoising preserves texture (right) while still
    removing noise in flat regions (left).
    """
    yy, xx = np.mgrid[0:h, 0:w] / float(max(h, w))
    base = 0.4 + 0.15 * xx
    tex = 0.10 * np.sin(2 * np.pi * xx * 48) * np.sin(2 * np.pi * yy * 48)
    mask = (np.arange(w)[None, :] >= w // 2).astype(np.float64)
    return np.clip(base + tex * mask, 0.02, None).astype(np.float64)
