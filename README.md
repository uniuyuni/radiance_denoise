# radiance_denoise

Real-time, edge-aware denoiser for **float32 / HDR linear** imagery. Tuned to
match (and aim past) a Lightroom-classic luminance+color noise reduction, while
running in a few milliseconds on the GPU.

Python is the entry point; all compute lives in a small C++ core with **CPU
(OpenMP)** and **Metal (Apple GPU)** backends (CUDA planned).

- **Linear in, linear out** — fits a `denoise → tonemap` production pipeline.
- **Density-preserving** — denoises in a perceptual space, so shadows don't wash
  out the way linear-light denoising + display gamma does (see the spec for why).
- **Fast** — 1024²×3 in **~6.5 ms** on an Apple M1 GPU, ~30–40 ms on the CPU.

Full algorithm and parameters: **[SPEC.md](SPEC.md)**.

## Install

### Python (with the native backend)

Uses a self-contained [pixi](https://pixi.sh) environment (numpy + OpenImageIO +
a C++ toolchain) and bundled EXR fixtures:

```bash
pixi install
pixi run build-native     # builds the CPU/Metal extension into the package
pixi run test             # 25 unit tests
```

Numpy-only reference (no native backend, no GPU) via pip:

```bash
pip install -e ".[exr]"   # numpy + OpenImageIO for EXR I/O
```

### C / C++

Builds a static core library `librdn.a` and the public header
`native/include/rdn/denoise.hpp`:

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build      # -> native/build/librdn.a
```

Consume it from your CMake project:

```cmake
add_subdirectory(native)             # provides the `rdn` target
target_link_libraries(myapp PRIVATE rdn)   # carries OpenMP + Metal linkage
```

(pybind11 is optional — found ⇒ the Python module is built too; absent ⇒ core only.)

## Usage

### Python

```python
import numpy as np
from radiance_denoise.native import denoise_native, metal_available

img = ...  # (H, W, 3) float32, linear light

out = denoise_native(img, luminance=50, color=50)   # device="auto" -> GPU if present
# out is linear float32, same shape; display with your tonemap/gamma.

print("GPU:", metal_available())
```

Pure-numpy reference (readable, no native build):

```python
from radiance_denoise import denoise
out = denoise(img, luminance=50, color=50)
```

Key parameters (both APIs):

| name | default | meaning |
|------|---------|---------|
| `luminance` | 50 | luma NR amount, 0–100 (linear: 0 = off, 100 = full) |
| `color` | 50 | chroma NR amount, 0–100 (linear: 0 = off, 100 = full) |
| `gamma`, `white` | 2.2, auto | perceptual transform — **match your display tonemap** so density is preserved end to end (`white` = linear value mapped to 1.0; auto = 99.5th percentile) |
| `device` | `"auto"` | `"auto"` / `"cpu"` / `"metal"` (native only) |
| `subsample` | 4 | fast guided-filter ratio; `1` = exact (numpy-identical), `4` ≈ same look, much faster (native only) |

### C++

```cpp
#include "rdn/denoise.hpp"

std::vector<float> in(H*W*C), out(H*W*C);   // row-major, linear light
rdn::Params p;                               // luminance=50, color=50, gamma=2.2, white=auto
rdn::denoise(in.data(), out.data(), H, W, C, p, rdn::Device::Auto);
```

A runnable example is in `native/example/example.cpp`.

## Layout

```
radiance_denoise/      Python package
  denoise.py           denoise() — numpy reference (perceptual, edge-aware)
  perceptual.py        the algorithm (perceptual-space, luma/chroma guided)
  native.py            denoise_native() — entry point to the C++/GPU core
  filters.py           O(N) box + guided filter (numpy)
  multiscale.py        a-trous utilities (noise-std estimation)
  noise_model.py       blind signal-dependent noise model (a, b) — shared utility
  precondition.py      VST hook to precondition a small learned denoiser (AI track)
  stacking.py          multi-frame align + robust merge (deep-shadow recovery)
  synth.py, io.py      test-scene generators / optional EXR I/O
native/                C++ core
  include/rdn/denoise.hpp   public C/C++ API
  src/cpu.cpp               CPU backend (OpenMP)
  src/metal.mm             Metal GPU backend (runtime-compiled shaders)
  src/dispatch.cpp         device selection
  bindings/module.cpp      pybind11 module
scripts/   validate + GPU comparison tools
tests/     numpy + native parity tests
```

## Relationship to radiance_codec

The signal/noise decomposition is shared with the `radiance_codec` project: the
denoiser is the codec's degrain front end, and the `noise_model` (var = a·I + b)
feeds distribution-faithful noise re-synthesis for near-lossless compression.
