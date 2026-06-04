# radiance_denoise

Lightweight, signal-dependent image denoiser for HDR / float imagery.

## Why this exists

Real photographic noise is **signal-dependent** (Poisson-Gaussian):
`var(I) = a*I + b`. A fixed-strength edge-preserving smoother fails because it
applies the same strength everywhere — too little in the dark (noisy) regions,
too much in the bright (clean) ones.

The fix is a classic but underused trick:

1. **Estimate** `(a, b)` blindly from the image (`noise_model.py`).
2. **Variance-stabilize** with a generalized Anscombe transform (VST) so the
   noise becomes unit-variance white Gaussian (`vst.py`).
3. **Smooth** with a cheap O(N) edge-preserving guided filter at a single fixed
   strength (`filters.py`).
4. **Invert** the VST.

The VST is what makes a dumb, fast filter adapt correctly to signal-dependent
noise — without any per-pixel strength bookkeeping.

The same VST preconditioning lets a *tiny* learned denoiser match a much larger
one: feed it VST-normalized input (`precondition.py`) so it only has to learn
one-level white-Gaussian denoising.

## Relationship to radiance_codec

The noise-model core is shared with the `radiance_codec` project. There, the
same decomposition powers distribution-faithful near-lossless compression:
remove the (provably incompressible) sensor noise, compress the clean signal,
and re-synthesize statistically-matching noise on decode.

## Install / run

This project ships a self-contained pixi environment (numpy + OpenImageIO +
pytest) and small EXR fixtures, so everything runs standalone:

```bash
pixi install
pixi run test                # unit tests (9 passing)
pixi run probe-noise-color   # confirm noise is white vs colored (bundled fixture)
pixi run validate            # noise reduction + edge preservation
```

Sample data lives in `data/` as small 512x512 EXR crops: a real Fujifilm capture
(colored sensor noise) and a smooth sky crop. No dependency on the radiance_codec
corpus.

Or use the pure-numpy core as a library (EXR I/O via the optional `exr` extra):

```bash
pip install -e .            # numpy only
pip install -e ".[exr]"     # + OpenImageIO for EXR I/O
```

## Usage

```python
import numpy as np
from radiance_denoise import estimate_noise, denoise

img = ...  # (H, W, C) float, linear light
model = estimate_noise(img)         # var(I) = a*I + b per channel
clean = denoise(img, strength=1.0)  # multiscale, adaptive, shadow-aware (default)

# optional tuning knobs:
#   strength        overall amount (e.g. 0.5 = gentler everywhere)
#   shadow_floor    gentleness in shadows; keeps faint dark detail (default 0.4,
#                   lower = gentler / more shadow grain; 1.0 = uniform)
#   coherence_gain  protect structure coherent across scales (default 3.0; 0 = off)
#   decorrelate     luma/chroma denoising; cuts color noise hard (default True, >=3ch)
#   adaptive=False  plain fixed-strength single map
```

### Multi-frame stacking (deep shadows)

Sub-noise shadow detail (CNR < 1) cannot be recovered faithfully from a single
frame by any method -- the signal is below the noise. The faithful fix is more
photons: stack an aligned burst / pixel-shift sequence. Noise drops ~sqrt(N), so
the detail becomes separable.

```python
from radiance_denoise import stack, estimate_noise

model = estimate_noise(frames[0])     # single-frame noise model
out = stack(frames, model=model)      # align + robust merge + reduced-noise denoise
```

`stack` aligns by phase correlation, rejects ghosting/outliers with a noise-model
sigma clip, then denoises the merged result (whose noise is ~1/N). In a synthetic
burst, PSNR rises ~+6 dB per 4x frames and the deep-shadow edge/texture that a
single frame loses is recovered.

## Layout

```
radiance_denoise/
  noise_model.py   blind signal-dependent noise estimation (a, b per channel)
  vst.py           generalized Anscombe forward / inverse
  filters.py       O(N) box + guided filter
  multiscale.py    a-trous decomposition + per-band Wiener (colored-noise denoise)
  nlm.py           fast non-local means (gradient + repeating-detail preservation)
  denoise.py       colored (default), nlm, vst, tier0; channel decorrelation
  stacking.py      multi-frame align + robust merge (faithful deep-shadow recovery)
  synth.py         colored Poisson-Gaussian noise + scene generator (for GT eval)
  precondition.py  VST normalization hook for a small learned denoiser
  io.py            optional EXR read/write (OpenImageIO)
probes/probe_noise_color.py   confirm noise is white vs colored
scripts/validate.py           noise reduction + edge preservation (real EXR)
scripts/validate_synthetic.py PSNR/MSE vs ground truth (white & colored noise)
tests/                        numpy-only unit tests
```

The real sensor noise is **colored** (spatially correlated, rho~0.6) — measured
by `probe_noise_color.py`. A single small-radius filter leaves the low-frequency
correlated component, so the default `colored` method uses a multiscale a-trous
decomposition with per-band empirical-Wiener shrinkage. On ground truth it beats
single-scale guided filtering by ~7-8 dB PSNR and removes the correlated noise.
