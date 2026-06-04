"""Generalized Anscombe variance-stabilizing transform (VST).

For Poisson-Gaussian noise with var(z) = a*z + b, the forward transform maps the
signal to a domain where the noise is approximately unit-variance white Gaussian.
Any single-strength denoiser then works near-optimally; invert afterwards.

Reference: Makitalo & Foi, "Optimal inversion of the generalized Anscombe
transformation for Poisson-Gaussian noise" (2013). We use the algebraic
(asymptotically unbiased) inverse, which round-trips exactly on noise-free input.
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-12


def gat_forward(z: np.ndarray, a: float, b: float) -> np.ndarray:
    """Forward generalized Anscombe transform for var(z) = a*z + b."""
    z = np.asarray(z, dtype=np.float64)
    if a <= _EPS:
        # Pure additive Gaussian: just normalize by the standard deviation.
        return z / np.sqrt(max(b, _EPS))
    inner = a * z + 0.375 * a * a + b
    return (2.0 / a) * np.sqrt(np.maximum(inner, 0.0))


def gat_inverse(D: np.ndarray, a: float, b: float, unbiased: bool = False) -> np.ndarray:
    """Inverse of :func:`gat_forward`.

    ``unbiased=False`` (default): the algebraic inverse, exact on noise-free input
    -- use it for exact round-trips.

    ``unbiased=True``: the closed-form unbiased inverse (Makitalo & Foi) intended
    for *denoised* Anscombe values. It removes the low-count bias that otherwise
    systematically brightens deep shadows after denoising.
    """
    D = np.asarray(D, dtype=np.float64)
    if a <= _EPS:
        return D * np.sqrt(max(b, _EPS))
    if unbiased:
        # D is the standard Anscombe value 2*sqrt(c + 3/8); recover the count c
        # with the Makitalo-Foi closed form, then map back to the signal domain.
        s32 = math.sqrt(1.5)
        dc = np.maximum(D, 2.0 * math.sqrt(0.375) + 1e-6)
        c = (dc / 2.0) ** 2 + 0.25 * s32 / dc - 1.375 / dc**2 + 0.625 * s32 / dc**3 - 0.125
        return a * c - b / a
    return a * D * D / 4.0 - 0.375 * a - b / a
