"""radiance_denoise — lightweight signal-dependent image denoising.

Core idea: real photographic noise is signal-dependent (Poisson-Gaussian),
var(I) = a*I + b. A fixed-strength smoother fails because it cannot adapt.
We estimate (a, b) blindly, apply a generalized Anscombe variance-stabilizing
transform (VST) so the noise becomes unit-variance white Gaussian, then run a
cheap O(N) edge-preserving guided filter, and invert the VST.

The same VST trick lets a *tiny* learned denoiser punch above its weight: feed
it VST-normalized input (see precondition.py) so it only has to learn one-level
white-Gaussian denoising instead of signal-dependent denoising across the whole
HDR range.

The noise-model core is shared with the radiance_codec project (degrain front
end + noise re-synthesis for distribution-faithful near-lossless compression).
"""

from .noise_model import NoiseModel, estimate_noise
from .vst import gat_forward, gat_inverse
from .filters import box_filter, guided_filter, guided_self
from .multiscale import atrous_decompose, atrous_reconstruct, denoise_multiscale_channel
from .nlm import nlm_denoise_channel
from .perceptual import denoise_perceptual, from_perceptual, to_perceptual
from .denoise import denoise
from .precondition import to_network_input, from_network_output
from .stacking import merge, register, shift_image, stack
from .synth import add_colored_noise, smooth_scene, textured_scene

__version__ = "0.4.0"

__all__ = [
    "NoiseModel",
    "estimate_noise",
    "gat_forward",
    "gat_inverse",
    "box_filter",
    "guided_filter",
    "guided_self",
    "atrous_decompose",
    "atrous_reconstruct",
    "denoise_multiscale_channel",
    "nlm_denoise_channel",
    "denoise_perceptual",
    "to_perceptual",
    "from_perceptual",
    "denoise",
    "to_network_input",
    "from_network_output",
    "add_colored_noise",
    "smooth_scene",
    "textured_scene",
    "stack",
    "merge",
    "register",
    "shift_image",
]
