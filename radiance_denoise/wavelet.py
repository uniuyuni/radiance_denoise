"""Wavelet (a-trous) soft-threshold denoising -- Lightroom-classic style.

Soft-thresholding (coring) shrinks each detail coefficient toward zero by a
per-band threshold:

    w' = sign(w) * max(|w| - T, 0)

Unlike a hard Wiener gain, this is gradual, so it does NOT create banding / steps
in smooth gradients, and a moderate threshold removes noise while leaving fine
grain (the behaviour of a Lightroom-style Luminance slider). The threshold per
band scales with that band's noise std (robust MAD estimate).
"""

from __future__ import annotations

import numpy as np

from .multiscale import _mad_std, atrous_decompose


def soft_threshold(w: np.ndarray, t) -> np.ndarray:
    """Soft threshold (coring): sign(w) * max(|w| - t, 0). Reduces large-coef contrast."""
    w = np.asarray(w, dtype=np.float64)
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)


def garrote_threshold(w: np.ndarray, t) -> np.ndarray:
    """Non-negative garrote: zero small coefs, but keep large ones almost intact.

    w' = w - t^2/w for |w| > t, else 0. Unlike soft thresholding it does NOT shrink
    strong detail, so contrast/density is preserved (no overall "thin"/washed look),
    while small (noise) coefficients are still removed smoothly (no banding).
    """
    w = np.asarray(w, dtype=np.float64)
    aw = np.abs(w)
    safe = np.where(aw > 0.0, w, 1.0)
    return np.where(aw > t, w - (np.asarray(t) ** 2) / safe, 0.0)


def wavelet_denoise_channel(
    d: np.ndarray, levels: int = 6, amount: float = 1.5, base_radius: int = 1, mode: str = "garrote"
) -> np.ndarray:
    """Denoise one channel by per-band thresholding of an a-trous transform.

    ``amount`` is the threshold in units of the per-band noise std (MAD). ``mode``
    is ``"garrote"`` (default; preserves contrast/density) or ``"soft"``.
    """
    bands, base = atrous_decompose(d, levels, base_radius=base_radius)
    out = np.array(base, dtype=np.float64, copy=True)
    thr = garrote_threshold if mode == "garrote" else soft_threshold
    for w in bands:
        sigma = _mad_std(w)
        out += thr(w, amount * sigma)
    return out
