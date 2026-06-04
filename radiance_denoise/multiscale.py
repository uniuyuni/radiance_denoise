"""Multiscale (a-trous) denoising for spatially-correlated (colored) noise.

A single small-radius edge-preserving filter cannot remove colored noise: when
neighboring noise samples are correlated, the low-frequency part of the noise
survives the filter and looks like signal. The fix is to spread the work over
scales.

This module does a shift-invariant a-trous decomposition (no decimation, no
resampling artifacts) into detail bands plus a base, then applies per-band
empirical-Wiener shrinkage. Each band's noise std is estimated robustly from the
band itself (MAD), so the colored noise's power in the coarser bands is removed
where a single fine filter would leave it. Edges survive because the local-
variance Wiener gain keeps high-variance regions.

Run in the VST domain (see vst.py) so the marginal noise is unit-variance; the
coloring (spatial correlation) is what this module handles.
"""

from __future__ import annotations

import numpy as np

from .filters import box_filter


def atrous_decompose(x: np.ndarray, levels: int, base_radius: int = 1):
    """Shift-invariant multiscale split. Returns (detail_bands, base).

    Exact reconstruction: ``x == sum(detail_bands) + base``.
    """
    x = np.asarray(x, dtype=np.float64)
    bands = []
    cur = x
    r = base_radius
    for _ in range(levels):
        smooth = box_filter(cur, r)
        bands.append(cur - smooth)
        cur = smooth
        r *= 2
    return bands, cur


def atrous_reconstruct(bands, base) -> np.ndarray:
    out = np.array(base, dtype=np.float64, copy=True)
    for w in bands:
        out += w
    return out


def _mad_std(w: np.ndarray) -> float:
    """Robust noise std via median absolute deviation (edges are sparse here)."""
    med = np.median(w)
    return float(1.4826 * np.median(np.abs(w - med)) + 1e-12)


def denoise_multiscale_channel(
    d: np.ndarray,
    levels: int = 4,
    strength: float = 1.0,
    var_radius: int = 3,
    base_radius: int = 1,
    adaptive: bool = True,
    detail_radius: int = 4,
    detail_gain: float = 1.0,
    coherence_gain: float = 3.0,
    brightness: np.ndarray | None = None,
    shadow_floor: float = 1.0,
    floor_pct: float | None = None,
) -> np.ndarray:
    """Denoise one (VST-domain) channel by per-band empirical-Wiener shrinkage.

    With ``adaptive=True`` (default) the effective strength is reduced where a
    smoothed local SNR indicates real detail/texture (so texture is preserved),
    and stays full in flat regions (so noise is removed). ``adaptive=False``
    reproduces the plain fixed-strength shrinkage.
    """
    bands, base = atrous_decompose(d, levels, base_radius=base_radius)
    out = np.array(base, dtype=np.float64, copy=True)
    strength_arr = np.asarray(strength, dtype=np.float64)
    nb = None if brightness is None else np.asarray(brightness, dtype=np.float64)
    nbands = len(bands)
    for k, w in enumerate(bands):
        # Shadow gentleness is scale-dependent: gentle on the fine detail bands
        # (keep faint dark detail) but full on the coarse bands (remove the
        # low-frequency mottle that would otherwise destroy smooth shadow gradients).
        if nb is not None and shadow_floor < 1.0 and nbands > 1:
            coarse = (k / (nbands - 1)) ** 2  # 0 finest .. 1 coarsest
            dark_mult = shadow_floor + (1.0 - shadow_floor) * nb
            eff_mult = dark_mult + (1.0 - dark_mult) * coarse
            s2 = (strength_arr * eff_mult) ** 2
        else:
            s2 = strength_arr ** 2

        sigma = _mad_std(w)
        sig2 = sigma * sigma
        mean = box_filter(w, var_radius)
        local_var = np.maximum(box_filter(w * w, var_radius) - mean * mean, 0.0)
        # Noise floor for the Wiener gain. The marginal MAD^2 over-estimates the
        # local-window noise variance for *colored* noise (correlated neighbours
        # -> smaller local variance), which over-removes. floor_pct instead reads
        # the noise-only level directly from the local-variance distribution.
        nfloor = sig2 if floor_pct is None else float(np.percentile(local_var, floor_pct))

        eff2 = s2
        if adaptive:
            # (a) smoothed regional SNR: high over high-contrast structure, ~0 in flat noise.
            signal_var = np.maximum(local_var - nfloor, 0.0)
            snr = box_filter(signal_var, detail_radius) / (nfloor + 1e-12)
            protect = detail_gain * snr

            # (b) cross-scale coherence: real structure persists to the neighbor
            # scale. It only *amplifies* the signal-based protection (multiplicative),
            # so colored noise -- which is coherent but carries no signal (snr~0) --
            # is still removed, while low-contrast dark detail (snr small but > 0) is
            # protected far more than its raw contrast would warrant.
            if coherence_gain > 0.0:
                nbr = bands[k + 1] if k + 1 < len(bands) else (bands[k - 1] if k > 0 else base)
                cross = box_filter(w * nbr, detail_radius)
                norm = np.sqrt(box_filter(w * w, detail_radius) * box_filter(nbr * nbr, detail_radius)) + 1e-12
                coh = np.clip(cross / norm, 0.0, 1.0)
                protect = protect * (1.0 + coherence_gain * coh)

            m = 1.0 / (1.0 + protect)  # in (0, 1]; small where structured -> preserved
            eff2 = s2 * m * m

        # Wiener gain: keep where structured, drop in flat noise.
        gain = np.maximum(0.0, 1.0 - eff2 * nfloor / (local_var + 1e-12))
        out += w * gain
    return out
