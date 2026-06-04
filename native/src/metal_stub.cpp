// Metal backend placeholder. Replaced by metal.mm (Objective-C++ + .metal shaders)
// once timing can be measured cleanly. Keeping the symbols here lets the rest of
// the build/dispatch/abstraction land now; CUDA will slot in the same way later.
#include "rdn/denoise.hpp"

#include <stdexcept>

namespace rdn {

bool metal_available() { return false; }

void denoise_metal(const float*, float*, int, int, int, const Params&) {
    throw std::runtime_error(
        "Metal backend not implemented yet; use device='cpu' (Auto already falls back to CPU)");
}

}  // namespace rdn
