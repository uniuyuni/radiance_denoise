// radiance_denoise native core — perceptual-space, edge-aware HDR denoise.
//
// Python is the entry point only; all compute lives here. The algorithm mirrors
// radiance_denoise/perceptual.py: denoise in a gamma-like perceptual space (not
// linear light), output linear, so shadow density/contrast is preserved.
//
// Backends: CPU (OpenMP, implemented) and GPU (Metal now, CUDA later) selected at
// runtime via Device. Each backend owns its full pipeline so a GPU can fuse
// kernels; only small host-side helpers are shared.
#pragma once

namespace rdn {

enum class Device { Auto, Cpu, Metal };

struct Params {
    float luminance = 50.0f;  // 0..100 luma NR strength
    float color = 50.0f;      // 0..100 chroma NR strength
    float gamma = 2.2f;       // perceptual transform; match downstream display
    float white = 0.0f;       // linear value mapped to 1.0 before gamma; <=0 => auto
    int lum_radius = 2;       // edge-preserving luma guided-filter radius
    int color_radius = 8;     // edge-aware chroma guided-filter radius
    int subsample = 4;        // fast guided filter ratio (1 = exact; chroma uses
                              // this, luma uses max(1, subsample/2)). Detail is
                              // preserved because the final apply uses the full-
                              // res guide; only the a/b statistics are low-res.
};

// in/out: row-major, H*W*C float32, C in {1,3,4} (extra channels passed through).
// Dispatches to the requested device (Auto = GPU if available, else CPU).
void denoise(const float* in, float* out, int H, int W, int C,
             const Params& p, Device dev);

// Backend entry points (full pipeline each).
void denoise_cpu(const float* in, float* out, int H, int W, int C, const Params& p);
bool metal_available();
void denoise_metal(const float* in, float* out, int H, int W, int C, const Params& p);

}  // namespace rdn
