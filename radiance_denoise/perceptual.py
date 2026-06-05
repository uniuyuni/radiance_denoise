"""Perceptual-space, edge-aware denoising with linear in / linear out.

Why a perceptual space: denoising in linear light and *then* applying the display
gamma makes shadows look washed out / thin -- removing the dark noise excursions
raises the linear mean, and the concave gamma then lifts it further (a Jensen
gap). Denoising in the same (gamma-like) space the image is *viewed* in preserves
density/contrast, matching how mature tools (e.g. a Lightroom-style pass) behave.

Pipeline (linear -> linear):
  1. forward perceptual transform  p = (linear / white) ** (1/gamma)
  2. decorrelate to luma / chroma (orthonormal opponent)
  3. luma: edge-preserving guided self-filter (gentle; keeps texture/grain)
  4. chroma: guided filter *guided by luma* (strong; edge-aware -> no color bleed
     across luminance or color edges, no desaturation)
  5. recombine, inverse perceptual transform -> linear

Built from public components only: orthonormal opponent transform, guided filter
(He, Sun & Tang 2010), a gamma perceptual curve. ``luminance``/``color`` are 0..100
strengths (the familiar Lightroom-style sliders). Set ``gamma``/``white`` to match
the display transform used downstream so density is preserved end to end.
"""

from __future__ import annotations

import math

import numpy as np

from .filters import guided_filter, guided_self
from .multiscale import _mad_std, atrous_decompose

_S3, _S2, _S6 = math.sqrt(3.0), math.sqrt(2.0), math.sqrt(6.0)

# "Full strength" guided-filter regularizers, in units of the perceptual noise
# std. luminance/color (0..100) then linearly blend toward this full denoise.
_LUM_K = 2.0
_COL_K = 6.0


def to_perceptual(linear: np.ndarray, white: float, gamma: float) -> np.ndarray:
    return (np.clip(np.asarray(linear, np.float64), 0.0, None) / white) ** (1.0 / gamma)


def from_perceptual(p: np.ndarray, white: float, gamma: float) -> np.ndarray:
    return (np.clip(np.asarray(p, np.float64), 0.0, None) ** gamma) * white


def _perceptual_noise(y: np.ndarray) -> float:
    bands, _ = atrous_decompose(y, 1)
    return _mad_std(bands[0])


def denoise_perceptual(
    linear: np.ndarray,
    luminance: float = 50.0,
    color: float = 50.0,
    gamma: float = 2.2,
    white: float | None = None,
    lum_radius: int = 2,
    color_radius: int = 8,
) -> np.ndarray:
    """Edge-aware denoise in a perceptual space; linear in, linear out.

    ``white`` (linear value mapped to 1.0 before gamma) defaults to a robust high
    percentile of the image. Match ``gamma``/``white`` to the downstream display.
    """
    src = np.asarray(linear)
    lin = src.astype(np.float64)
    squeeze = lin.ndim == 2
    if squeeze:
        lin = lin[:, :, None]
    chans = lin.shape[2]

    if white is None:
        white = float(np.percentile(lin[:, :, : min(chans, 3)].mean(2), 99.5)) + 1e-8

    p = to_perceptual(lin, white, gamma)

    if chans >= 3:
        d0, d1, d2 = p[:, :, 0], p[:, :, 1], p[:, :, 2]
        y = (d0 + d1 + d2) / _S3
        c1 = (d0 - d2) / _S2
        c2 = (d0 - 2.0 * d1 + d2) / _S6

        sig = _perceptual_noise(y)
        # Fixed "full strength" filters; luminance/color are a 0..100 linear MIX
        # toward them. The chroma cross-guided filter removes ~all color noise
        # regardless of eps (luma/chroma noise are uncorrelated -> a~0), so eps
        # cannot meter strength -- the blend does, giving a meaningful slider.
        lum_eps = (_LUM_K * sig) ** 2 + 1e-12
        col_eps = (_COL_K * sig) ** 2 + 1e-12
        tl = max(luminance, 0.0) / 100.0
        tc = max(color, 0.0) / 100.0

        yf = guided_self(y, lum_radius, lum_eps)            # edge-preserving luma
        yd = y + tl * (yf - y)
        c1f = guided_filter(yd, c1, color_radius, col_eps)  # luma-guided chroma
        c2f = guided_filter(yd, c2, color_radius, col_eps)
        c1d = c1 + tc * (c1f - c1)
        c2d = c2 + tc * (c2f - c2)

        r = yd / _S3 + c1d / _S2 + c2d / _S6
        g = yd / _S3 - 2.0 * c2d / _S6
        b = yd / _S3 - c1d / _S2 + c2d / _S6
        pd = np.stack([r, g, b] + [p[:, :, c] for c in range(3, chans)], axis=2)
    else:
        sig = _perceptual_noise(p[:, :, 0])
        lum_eps = (_LUM_K * sig) ** 2 + 1e-12
        tl = max(luminance, 0.0) / 100.0
        yf = guided_self(p[:, :, 0], lum_radius, lum_eps)
        pd = (p[:, :, 0] + tl * (yf - p[:, :, 0]))[:, :, None]

    out = from_perceptual(pd, white, gamma)
    out = out[:, :, 0] if squeeze else out
    return out.astype(src.dtype, copy=False)
