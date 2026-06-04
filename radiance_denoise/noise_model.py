"""Blind signal-dependent noise estimation.

Estimates a Poisson-Gaussian noise model var(I) = a*I + b per channel directly
from a single image, with no calibration data. The estimator finds genuinely
flat blocks (low residual after removing a local plane) at each intensity level
and reads the noise floor off the flattest of them, so real image structure does
not inflate the estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NoiseModel:
    """Signal-dependent Poisson-Gaussian noise: var(I) = a*I + b, per channel.

    a is the Poisson/shot-noise gain, b is the read-noise variance. For a
    well-exposed photographic capture a dominates (shot-noise limited).
    """

    a: np.ndarray  # shape (C,)
    b: np.ndarray  # shape (C,)

    @property
    def channels(self) -> int:
        return int(self.a.shape[0])

    def variance(self, intensity: np.ndarray, ch: int) -> np.ndarray:
        return np.maximum(self.a[ch] * np.asarray(intensity) + self.b[ch], 0.0)

    def sigma(self, intensity: np.ndarray, ch: int) -> np.ndarray:
        return np.sqrt(self.variance(intensity, ch))

    def as_dict(self) -> dict:
        return {"a": self.a.tolist(), "b": self.b.tolist()}


def _plane_removed_std(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-block mean and std of the residual after removing a least-squares plane.

    blocks: (N, B, B). Uses the closed form for a centered symmetric grid where
    the x, y and constant basis are mutually orthogonal.
    """
    B = blocks.shape[-1]
    xs = np.arange(B) - (B - 1) / 2.0
    X, Y = np.meshgrid(xs, xs)
    Sxx = float((X * X).sum())
    Syy = float((Y * Y).sum())
    m = blocks.mean(axis=(1, 2), keepdims=True)
    zc = blocks - m
    Sxz = (zc * X).sum(axis=(1, 2))
    Syz = (zc * Y).sum(axis=(1, 2))
    Szz = (zc * zc).sum(axis=(1, 2))
    rss = Szz - Sxz**2 / Sxx - Syz**2 / Syy
    var = np.clip(rss / (B * B - 3), 0.0, None)
    return m.reshape(-1), np.sqrt(var)


def estimate_noise(
    image: np.ndarray,
    block: int = 16,
    nbins: int = 12,
    flat_percentile: float = 0.05,
    min_per_bin: int = 20,
) -> NoiseModel:
    """Estimate var(I) = a*I + b per channel from a single image.

    Parameters
    ----------
    image : (H, W) or (H, W, C) float array (linear light recommended).
    block : flat-block size for local noise probing.
    nbins : number of intensity bins for the variance-vs-intensity fit.
    flat_percentile : per bin, take this low percentile of block std as the
        noise floor (the flattest blocks at that intensity).
    min_per_bin : minimum blocks required for a bin to contribute to the fit.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 2:
        img = img[:, :, None]
    H, W, C = img.shape

    a_list: list[float] = []
    b_list: list[float] = []
    for c in range(C):
        z = img[:, :, c]
        h = H - H % block
        w = W - W % block
        if h < block or w < block:
            a_list.append(0.0)
            b_list.append(float(np.var(z)))
            continue
        z = z[:h, :w]
        blocks = (
            z.reshape(h // block, block, w // block, block)
            .transpose(0, 2, 1, 3)
            .reshape(-1, block, block)
        )
        mu, sd = _plane_removed_std(blocks)

        lo, hi = np.quantile(mu, 0.02), np.quantile(mu, 0.98)
        pts_I: list[float] = []
        pts_v: list[float] = []
        if hi > lo:
            edges = np.linspace(lo, hi, nbins + 1)
            for i in range(nbins):
                sel = (mu >= edges[i]) & (mu < edges[i + 1])
                if int(sel.sum()) >= min_per_bin:
                    pts_I.append(float(mu[sel].mean()))
                    pts_v.append(float(np.quantile(sd[sel], flat_percentile) ** 2))

        if len(pts_I) >= 2:
            I = np.array(pts_I)
            V = np.array(pts_v)
            A = np.vstack([I, np.ones_like(I)]).T
            sol, *_ = np.linalg.lstsq(A, V, rcond=None)
            a, b = float(sol[0]), float(sol[1])
        else:
            # Not enough flat bins: fall back to a constant-variance estimate.
            a = 0.0
            b = float(np.quantile(sd, flat_percentile) ** 2) if sd.size else float(np.var(z))

        # Read-noise variance is non-negative; clamping also keeps the VST
        # argument (a*I + 3a^2/8 + b) >= 0 for non-negative radiance, so the
        # Anscombe transform stays exactly invertible.
        a_list.append(max(a, 0.0))
        b_list.append(max(b, 0.0))

    return NoiseModel(a=np.array(a_list), b=np.array(b_list))
