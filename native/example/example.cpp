// Minimal C++ usage of the radiance_denoise core. Build: see README.
#include "rdn/denoise.hpp"

#include <cstdio>
#include <vector>

int main() {
    int H = 256, W = 256, C = 3;
    std::vector<float> in((size_t)H * W * C, 0.2f), out(in.size());
    // a little structure so the result isn't trivial
    for (int i = 0; i < H * W; ++i) in[(size_t)i * C] = 0.2f + 0.3f * ((i / W) / float(H));

    rdn::Params p;                 // luminance=50, color=50, gamma=2.2, white=auto
    rdn::denoise(in.data(), out.data(), H, W, C, p, rdn::Device::Auto);

    std::printf("denoised %dx%dx%d  in[0]=%.3f out[0]=%.3f\n", H, W, C, in[0], out[0]);
    return 0;
}
