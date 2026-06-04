#include "rdn/denoise.hpp"

namespace rdn {

void denoise(const float* in, float* out, int H, int W, int C,
             const Params& p, Device dev) {
    bool want_gpu = dev == Device::Metal || (dev == Device::Auto && metal_available());
    if (want_gpu) {
        denoise_metal(in, out, H, W, C, p);  // throws if explicitly requested but unavailable
        return;
    }
    denoise_cpu(in, out, H, W, C, p);
}

}  // namespace rdn
