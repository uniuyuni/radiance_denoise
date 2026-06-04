"""Denoising pipelines.

Two tiers, both cheap and O(N):

- ``tier0``: a single self-guided filter whose regularization is derived from the
  estimated noise level. Lightest possible; signal-dependence handled only by a
  global scale.
- ``vst`` (default, recommended): generalized Anscombe transform so the noise is
  unit-variance white Gaussian, one self-guided filter at a fixed strength, then
  inverse transform. This is what makes a dumb filter adapt correctly to
  signal-dependent noise.
"""

from __future__ import annotations

import math

import numpy as np

from .filters import box_filter, guided_self
from .multiscale import denoise_multiscale_channel
from .nlm import nlm_denoise_channel
from .noise_model import NoiseModel, estimate_noise
from .perceptual import denoise_perceptual
from .vst import gat_forward, gat_inverse
from .wavelet import wavelet_denoise_channel


def denoise(
    image: np.ndarray,
    strength: float = 1.0,
    model: NoiseModel | None = None,
    method: str = "colored",
    radius: int = 2,
    levels: int = 4,
    adaptive: bool = True,
    coherence_gain: float = 3.0,
    shadow_floor: float = 0.4,
    floor_pct: float | None = None,
    patch_radius: int = 2,
    search_radius: int = 5,
    decorrelate: bool = True,
    chroma_boost: float = 1.5,
    luminance: float = 50.0,
    color: float = 50.0,
    gamma: float = 2.2,
    white: float | None = None,
) -> np.ndarray:
    """Denoise a (H, W) or (H, W, C) image.

    Parameters
    ----------
    image : input float image (linear light recommended).
    strength : smoothing strength. In VST mode this is the noise-multiple that
        gets smoothed (1.0 ~ remove one sigma of noise); higher = smoother.
    model : optional precomputed NoiseModel; estimated blindly if omitted.
    method : ``"colored"`` (default; fast multiscale), ``"nlm"`` (non-local means,
        best at preserving smooth gradients + repeating detail, slower), ``"vst"``
        or ``"tier0"`` (lightest, single-scale guided filter).
    radius : guided-filter window radius.
    levels : number of a-trous scales for the ``"colored"`` method.
    adaptive : (``"colored"`` only) auto-reduce strength over detail/texture and
        keep full strength in flat regions. Default ``True``; set ``False`` for
        plain fixed-strength behavior.
    coherence_gain : (``"colored"`` + adaptive) how strongly to protect structure
        that is coherent across scales (preserves low-contrast dark detail). 0
        disables; default 3.0.
    shadow_floor : (``"colored"`` only) strength multiplier in the deepest shadows,
        ramping up to full strength in highlights. Lower = gentler on shadows (keeps
        faint dark detail, leaves more shadow noise). 1.0 disables; default 0.4.
    decorrelate : for >=3 channels, denoise in an orthonormal luma/chroma space so
        achromatic detail is kept in luma and channel-independent (color) noise is
        removed harder in chroma. Default ``True``; large chroma-noise reduction.
    chroma_boost : extra strength applied to chroma channels when ``decorrelate``.
    """
    src = np.asarray(image)
    img = src.astype(np.float64)
    squeeze = img.ndim == 2
    if squeeze:
        img = img[:, :, None]
    _, _, C = img.shape

    if model is None and method != "lr":
        model = estimate_noise(img)

    out = np.empty_like(img)

    if decorrelate and C >= 3 and method in ("colored", "nlm"):
        # Channel-decorrelated denoising. The noise is channel-independent but
        # achromatic detail (e.g. fabric texture) is correlated across channels.
        # An orthonormal opponent transform (after per-channel VST) concentrates
        # that detail in luma -- raising its CNR by ~sqrt(3) -- while keeping the
        # noise white in every output channel. Luma is denoised gently; chroma is
        # mostly noise, so it is denoised harder.
        s3, s2, s6 = math.sqrt(3.0), math.sqrt(2.0), math.sqrt(6.0)
        d0 = gat_forward(img[:, :, 0], float(model.a[0]), float(model.b[0]))
        d1 = gat_forward(img[:, :, 1], float(model.a[1]), float(model.b[1]))
        d2 = gat_forward(img[:, :, 2], float(model.a[2]), float(model.b[2]))
        y = (d0 + d1 + d2) / s3
        c1 = (d0 - d2) / s2
        c2 = (d0 - 2.0 * d1 + d2) / s6

        nb = None
        if shadow_floor < 1.0:
            sig = box_filter(img[:, :, :3].mean(2), 6)
            hi = float(np.percentile(sig, 90)) + 1e-12
            nb = np.clip(sig / hi, 0.0, 1.0)

        def _dn(ch, s, bright):
            if method == "nlm":
                return nlm_denoise_channel(ch, h=s, patch_radius=patch_radius, search_radius=search_radius)
            return denoise_multiscale_channel(
                ch, levels=levels, strength=s, adaptive=adaptive, coherence_gain=coherence_gain,
                brightness=bright, shadow_floor=shadow_floor if bright is not None else 1.0,
                floor_pct=floor_pct,
            )

        yd = _dn(y, strength, nb)
        cb = float(strength) * float(chroma_boost)
        c1d = _dn(c1, cb, None)
        c2d = _dn(c2, cb, None)

        r = yd / s3 + c1d / s2 + c2d / s6
        g = yd / s3 - 2.0 * c2d / s6
        bch = yd / s3 - c1d / s2 + c2d / s6
        for c, dd in zip(range(3), (r, g, bch)):
            out[:, :, c] = gat_inverse(dd, float(model.a[c]), float(model.b[c]))
        for c in range(3, C):
            out[:, :, c] = img[:, :, c]
        return out.astype(src.dtype, copy=False)

    if method == "lr":
        # Lightroom-classic style, perceptual-space, edge-aware. Denoising in a
        # gamma-like perceptual space (not linear light) preserves shadow density
        # / contrast -- linear-light denoising followed by the display gamma washes
        # shadows out (Jensen gap). Output is linear; match gamma/white to the
        # downstream display so density is preserved end to end. See perceptual.py.
        return denoise_perceptual(src, luminance=luminance, color=color, gamma=gamma, white=white)

    for c in range(C):
        z = img[:, :, c]
        a, b = float(model.a[c]), float(model.b[c])
        if method == "vst":
            d = gat_forward(z, a, b)
            # Noise is ~unit variance in the VST domain, so eps ~ strength^2.
            q = guided_self(d, radius, eps=float(strength) ** 2)
            out[:, :, c] = gat_inverse(q, a, b)
        elif method == "tier0":
            sigma_med = float(np.median(model.sigma(z, c)))
            eps = (float(strength) * sigma_med) ** 2 + 1e-12
            out[:, :, c] = guided_self(z, radius, eps)
        elif method == "nlm":
            d = gat_forward(z, a, b)
            q = nlm_denoise_channel(d, h=strength, patch_radius=patch_radius, search_radius=search_radius)
            out[:, :, c] = gat_inverse(q, a, b)
        elif method == "colored":
            d = gat_forward(z, a, b)
            nb = None
            if shadow_floor < 1.0:
                sig = box_filter(z, 6)
                hi = float(np.percentile(sig, 90)) + 1e-12
                nb = np.clip(sig / hi, 0.0, 1.0)  # normalized brightness in [0, 1]
            q = denoise_multiscale_channel(
                d, levels=levels, strength=strength, adaptive=adaptive,
                coherence_gain=coherence_gain, brightness=nb, shadow_floor=shadow_floor,
                floor_pct=floor_pct,
            )
            out[:, :, c] = gat_inverse(q, a, b)
        else:
            raise ValueError(f"unknown method {method!r} (use 'colored', 'nlm', 'vst', or 'tier0')")

    res = out[:, :, 0] if squeeze else out
    return res.astype(src.dtype, copy=False)
