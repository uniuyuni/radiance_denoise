# radiance_denoise — Specification

Edge-aware denoiser for float32 linear HDR. The production method is a
**perceptual-space, luma/chroma guided filter**; this document specifies the
algorithm, parameters, backends, and numerics.

---

## 1. Goal & design choices

- **Linear in, linear out.** Production order is `denoise → tonemap`; the
  denoiser takes linear radiance and returns linear radiance.
- **Match a Lightroom-classic Luminance+Color pass**, then exceed it on edge
  sharpness and color cleanliness.
- **Real time.** A few milliseconds at 1024²; native CPU/GPU, Python only at the
  edge.

### 1.1 Why a perceptual space (the key decision)

Denoising in linear light and *then* applying the display gamma washes shadows
out. Removing the dark noise excursions raises the local linear **mean**, and the
concave display gamma lifts it further. Formally, for noisy shadow samples and a
concave gamma `g`, denoise-then-gamma gives `g(E[x])` while gamma-then-denoise
gives `E[g(x)]`, and `E[g(x)] < g(E[x])` (Jensen). Linear-space denoising sits at
the brighter/thinner `g(E[x])`.

A mature tool effectively denoises in the gamma-like space it is *viewed* in,
preserving density. So we **transform to a perceptual space, denoise there, and
invert**. With matched `gamma`/`white`, the linear output displays with the
shadow density intact (round-trip identity).

---

## 2. Pipeline

Input: linear `x`, shape `(H, W, C)`, `C ≥ 3` (extra channels pass through; `C<3`
uses the luma-only path). Constants `S3=√3, S2=√2, S6=√6`.

1. **White point.** `white` = 99.5th percentile of the mean of the first 3
   channels (or supplied). It is the linear value mapped to 1.0.

2. **Perceptual forward** (per channel):
   `p = (max(x, 0) / white)^(1/γ)`.

3. **Orthonormal opponent transform** (decorrelate luma/chroma):
   ```
   Y  = (p0 + p1 + p2) / S3
   C1 = (p0 − p2)      / S2
   C2 = (p0 − 2·p1 + p2) / S6
   ```
   The transform is orthonormal, so noise stays white in `Y, C1, C2` while
   achromatic detail concentrates in `Y`.

4. **Noise estimate** (perceptual luma): finest à trous detail band
   `d = Y − box(Y, r=1)`, then robust std
   `σ = 1.4826 · median(|d − median(d)|)`.
   **Fixed full-strength** regularizers: `lum_eps = (2σ)²`, `col_eps = (6σ)²`.
   The sliders are blend amounts: `tl = luminance/100`, `tc = color/100`.

5. **Luma — edge-preserving + blend.** Self-guided filter then mix toward it:
   `Yf = guided(Y, Y, r=2, lum_eps)`, `Yd = Y + tl·(Yf − Y)`.

6. **Chroma — edge-aware (guided by luma) + blend.**
   `C1f = guided(Yd, C1, r=8, col_eps)`, `C1d = C1 + tc·(C1f − C1)` (same for C2).
   Using denoised luma as the guide stops color bleeding across luminance/color
   edges and prevents desaturation.

   *Why blend instead of metering with eps:* luma and chroma noise are
   uncorrelated, so the cross-guided filter drives the guided coefficient `a → 0`
   and smooths chroma to its local mean **regardless of `col_eps`**. eps cannot
   meter chroma strength; the linear blend can. The same blend is applied to luma
   for a single, predictable 0–100 response (residual noise ∝ `1 − slider/100`).

7. **Inverse opponent:**
   ```
   r = Yd/S3 + C1d/S2 + C2d/S6
   g = Yd/S3 − 2·C2d/S6
   b = Yd/S3 − C1d/S2 + C2d/S6
   ```

8. **Perceptual inverse** → linear: `x' = max(p', 0)^γ · white`.

---

## 3. Guided filter

Edge-preserving smoothing of input `P` by guide `I` (He, Sun & Tang 2010), all
means via an O(N) box filter of radius `r`:

```
mean_I = box(I);  mean_P = box(P)
var_I  = box(I·I) − mean_I²
cov    = box(I·P) − mean_I·mean_P
a = cov / (var_I + ε);   b = mean_P − a·mean_I
q = box(a)·I + box(b)
```

### 3.1 Fast guided filter (subsampling)

For `subsample = s > 1` (He & Sun 2015): compute `a, b` on an `s`-subsampled grid
with radius `r/s`, **bilinearly upsample** `a, b` to full resolution, then apply
`q = a↑·I + b↑` against the **full-resolution guide**. Edges/detail survive
because only the slowly-varying `a, b` statistics are low-res. Chroma uses `s`;
luma uses `s/2` (it carries detail). `s = 1` is the exact filter.

The box itself is O(N) regardless of `r`, so subsampling wins by reducing pixel
count, not radius.

---

## 4. Parameters

| name | default | range | effect |
|------|---------|-------|--------|
| `luminance` | 50 | 0–100 | luma NR amount — linear blend toward the full denoise (0 = off, 100 = full); residual noise ∝ `1 − luminance/100` |
| `color` | 50 | 0–100 | chroma NR amount — same linear blend |
| `gamma` | 2.2 | >0 | perceptual curve exponent; **match the display** |
| `white` | auto | >0 | linear value → 1.0 before gamma; **match the display** |
| `lum_radius` | 2 | — | luma guided-filter window |
| `color_radius` | 8 | — | chroma guided-filter window (large = strong color NR) |
| `subsample` | 4 | ≥1 | fast guided ratio; 1 = exact, 4 ≈ identical look, faster |

**Density preservation requires `gamma`/`white` to match the downstream display
tonemap.** With `tonemap(x) = (x/white)^(1/γ)`, `tonemap(denoise(x))` equals the
perceptual-space result exactly (round-trip identity).

---

## 5. Backends

Public entry `rdn::denoise(in, out, H, W, C, Params, Device)` /
`denoise_native(..., device=)`. `Device::Auto` selects Metal when available, else
CPU. Each backend owns the full pipeline.

### 5.1 CPU (OpenMP)

- Separable box filter as an allocation-free sliding running-sum, parallel over
  rows then columns.
- All per-pixel stages (`pow`, opponent, recombine) parallelized.
- `white`/`σ` estimated on a strided ~64k-sample (a global statistic) to avoid a
  serial median bottleneck; in exact mode (`subsample=1`) the full image is used.

### 5.2 Metal (Apple GPU)

- Shaders **compiled at runtime** (`newLibraryWithSource`) — only
  `Metal.framework` is needed, not the offline `metal` compiler / full Xcode.
- Kernels: `forward_opponent`, `boxsum_h`/`boxmean_v`, `mul_sq_cross`, `ab_stats`,
  `apply_ab`, `sub`, `downsample_nn`, `upsample_bilinear`, `recombine_inverse`.
  One encoder per dispatch (in-order ⇒ correct data dependencies).
- Flow: `white` (CPU, linear sample) → GPU forward+opponent+detail band → `σ`
  (CPU, strided sample of the band in **unified memory** — no copy) → GPU guided
  luma + luma-guided chroma → recombine+inverse.
- **Reusable buffer pool** keyed by image size; no per-frame allocation.

CUDA can follow the same kernel structure (the abstraction is `Device`).

---

## 6. Numerics & parity

- Native buffers are float32; reductions accumulate in double.
- `subsample = 1` (exact) matches the numpy reference to **rel ≈ 1e-6**.
- GPU vs CPU (both exact) ≈ **5e-4** (sampled σ + float op order).
- `subsample = 4` vs exact ≈ **1.2e-2** on real images — visually identical.
- Output is non-negative and finite; shape/dtype preserved.

---

## 7. Performance

Apple M1 (8-core GPU), 1024×1024×3, steady state:

| backend | setting | time |
|---------|---------|------|
| Metal | `subsample=4` | **6.5 ms** min / 9.4 ms median |
| Metal | `subsample=1` (exact) | ~17 ms |
| CPU (OpenMP) | `subsample=4` | ~32 ms |
| CPU (OpenMP) | `subsample=1` | ~120 ms |
| numpy reference | — | ~3 s |

Metal breakdown (`RDN_METAL_TIMING=1`): copyin ~0.5, forward+band ~1.6, σ(CPU)
~1.3, guided+recombine ~5, copyout ~0.5 ms.

---

## 8. Build

- CMake ≥ 3.20, C++20. `cmake -S native -B native/build` →
  `librdn.a` (+ `_native` Python module if pybind11 is found).
- OpenMP via `find_package(OpenMP)` (conda `llvm-openmp`).
- Apple: `metal.mm` compiled as Objective-C++ (`-x objective-c++ -fobjc-arc`),
  links `Metal` + `Foundation`. Non-Apple builds use a stub (CPU only).
- The `rdn` target propagates OpenMP + framework linkage to consumers.

---

## 9. API reference

### Python

```python
denoise(image, luminance=50.0, color=50.0, gamma=2.2, white=None)            # numpy
denoise_native(image, luminance=50.0, color=50.0, gamma=2.2, white=None,
               device="auto", subsample=4)                                   # native
metal_available() -> bool
```

`image` is `(H, W)` or `(H, W, C)`; returned as float32, same shape, linear.

### C++ (`rdn/denoise.hpp`)

```cpp
struct Params {
    float luminance = 50, color = 50, gamma = 2.2f, white = 0;  // white<=0 => auto
    int lum_radius = 2, color_radius = 8, subsample = 4;
};
enum class Device { Auto, Cpu, Metal };

void denoise(const float* in, float* out, int H, int W, int C,
             const Params&, Device);            // row-major, H*W*C float32
bool metal_available();
```

---

## 10. Secondary utilities

Independent of the denoise method; kept for related workflows.

- **`noise_model`** — blind signal-dependent noise estimation `var(I) = a·I + b`
  per channel (flat-block fit). Shared with `radiance_codec` for noise
  re-synthesis.
- **`precondition`** (`vst.py`) — generalized Anscombe VST so a *small* learned
  denoiser only has to learn one-level white-Gaussian denoising: feed it
  VST-normalized input, invert the VST on the output (the AI track).
- **`stacking`** — phase-correlation align + noise-model robust merge of a burst.
  Deep-shadow detail below the single-frame noise floor (CNR < 1) is
  unrecoverable from one frame by any method; stacking N frames drops noise
  ~√N and makes it separable. The merged result is then denoised.
