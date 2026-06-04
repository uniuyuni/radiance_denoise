"""Multi-frame stacking.

The only way to *faithfully* recover sub-noise shadow detail from a single
camera is to collect more photons: average N aligned frames and the noise drops
~sqrt(N) (CNR rises ~sqrt(N)), so detail that was below the noise floor becomes
separable. This is lightweight and deterministic: align, robustly average, then
optionally run the single-frame denoiser on the (much cleaner) result.

Pipeline:
  1. register each frame to a reference by phase correlation (global translation).
  2. robust merge: per pixel, reject frames that deviate from the median by more
     than kappa * sigma(noise model) -- this removes ghosting / moving objects /
     hot pixels -- and average the rest.
  3. the merged noise is ~1/N of a single frame, so post-denoise (if any) uses a
     reduced noise model.
"""

from __future__ import annotations

import numpy as np

from .denoise import denoise
from .noise_model import NoiseModel


def _luma(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 2 else x[:, :, :3].mean(2)


def register(ref: np.ndarray, img: np.ndarray) -> tuple[int, int]:
    """Integer-pixel translation (dy, dx) to apply to ``img`` to align it to ``ref``."""
    r = np.asarray(_luma(ref), np.float64)
    g = np.asarray(_luma(img), np.float64)
    r = r - r.mean()
    g = g - g.mean()
    cps = np.fft.rfft2(r) * np.conj(np.fft.rfft2(g))
    corr = np.fft.irfft2(cps / (np.abs(cps) + 1e-12), s=r.shape)
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    h, w = r.shape
    sy = py if py <= h // 2 else py - h
    sx = px if px <= w // 2 else px - w
    return sy, sx


def shift_image(img: np.ndarray, dy: int, dx: int):
    """Translate ``img`` by (dy, dx) with zero fill; returns (shifted, valid_mask)."""
    out = np.zeros_like(img)
    m = np.zeros(img.shape[:2], np.float64)
    h, w = img.shape[:2]
    ys = slice(max(0, dy), h + min(0, dy))
    yt = slice(max(0, -dy), h + min(0, -dy))
    xs = slice(max(0, dx), w + min(0, dx))
    xt = slice(max(0, -dx), w + min(0, -dx))
    out[ys, xs] = img[yt, xt]
    m[ys, xs] = 1.0
    return out, m


def _sigma(signal: np.ndarray, model: NoiseModel) -> np.ndarray:
    a = np.asarray(model.a, np.float64)
    b = np.asarray(model.b, np.float64)
    if signal.ndim == 2:
        a, b = float(a.reshape(-1)[0]), float(b.reshape(-1)[0])
    return np.sqrt(np.maximum(a * np.clip(signal, 0, None) + b, 1e-12))


def merge(frames, model: NoiseModel | None = None, align: bool = True, kappa: float | None = 3.0):
    """Align and robustly average frames. Returns (merged, effective_frame_count)."""
    frames = [np.asarray(f, np.float64) for f in frames]
    if len(frames) == 0:
        raise ValueError("need at least one frame")
    ref = frames[0]
    color = ref.ndim == 3

    aligned, masks = [], []
    for i, f in enumerate(frames):
        if align and i > 0:
            dy, dx = register(ref, f)
            fa, m = shift_image(f, dy, dx)
        else:
            fa, m = f.copy(), np.ones(f.shape[:2])
        aligned.append(fa)
        masks.append(m)

    stk = np.stack(aligned, 0)
    w = np.stack(masks, 0)
    if kappa is not None and len(frames) >= 3:
        med = np.median(stk, axis=0)
        sig = _sigma(med, model) if model is not None else (np.std(stk, axis=0) + 1e-9)
        keep = np.abs(stk - med[None]) <= kappa * sig[None]
        if color:
            keep = keep.all(axis=-1)
        w = w * keep

    wsum = w.sum(0)
    w_b = w[..., None] if color else w
    denom = np.maximum(wsum[..., None] if color else wsum, 1e-9)
    merged = (stk * w_b).sum(0) / denom
    return merged, wsum


def stack(
    frames,
    model: NoiseModel | None = None,
    align: bool = True,
    kappa: float | None = 3.0,
    post_denoise: bool = True,
    strength: float = 0.5,
    **denoise_kwargs,
) -> np.ndarray:
    """Align + robustly merge frames, then (optionally) denoise the merged result.

    ``model`` is the single-frame noise model; after merging N frames the noise is
    ~1/N, so the post-denoise uses a reduced model.
    """
    merged, n_eff = merge(frames, model=model, align=align, kappa=kappa)
    if post_denoise and model is not None:
        valid = n_eff[n_eff > 0]
        n = max(float(np.median(valid)) if valid.size else 1.0, 1.0)
        reduced = NoiseModel(a=np.asarray(model.a) / n, b=np.asarray(model.b) / n)
        merged = denoise(merged, model=reduced, strength=strength, **denoise_kwargs)
    return merged
