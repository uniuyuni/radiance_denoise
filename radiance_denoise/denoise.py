"""Public denoising entry point.

The denoiser is perceptual-space and edge-aware (see ``perceptual.py``): it
denoises in a gamma-like perceptual space and outputs linear, so shadow
density/contrast is preserved (linear-light denoising + a display gamma washes
shadows out). For real-time use call the native backend
(:func:`radiance_denoise.native.denoise_native`, CPU/OpenMP or Metal GPU); this
numpy implementation is the readable reference.
"""

from __future__ import annotations

import numpy as np

from .perceptual import denoise_perceptual


def denoise(
    image: np.ndarray,
    luminance: float = 50.0,
    color: float = 50.0,
    gamma: float = 2.2,
    white: float | None = None,
) -> np.ndarray:
    """Perceptual-space, edge-aware denoise. Linear in, linear out.

    ``luminance``/``color`` are 0..100 strengths (Lightroom-style). Match
    ``gamma``/``white`` to the downstream display so density is preserved end to
    end (``white`` defaults to a robust high percentile of the image). See
    ``perceptual.py`` for the algorithm and ``native.py`` for the fast backend.
    """
    return denoise_perceptual(image, luminance=luminance, color=color, gamma=gamma, white=white)
