"""VST preconditioning for a *small* learned denoiser (the AI track).

A tiny CNN usually underperforms because it is forced to learn signal-dependent
denoising across the whole HDR range. Move that hard part into a deterministic
transform: VST-normalize the input so the network only ever sees unit-variance
white Gaussian noise (a single, homogeneous problem). A 4-8 layer net is then
enough to match a much larger one.

Usage::

    x, model = to_network_input(noisy)      # feed x to the small net
    y_hat = net(x)                          # net trained for unit-var white noise
    denoised = from_network_output(y_hat, model)
"""

from __future__ import annotations

import numpy as np

from .noise_model import NoiseModel, estimate_noise
from .vst import gat_forward, gat_inverse


def to_network_input(
    image: np.ndarray, model: NoiseModel | None = None
) -> tuple[np.ndarray, NoiseModel]:
    """VST-normalize ``image`` to ~unit-variance white-Gaussian noise.

    Returns the normalized image and the NoiseModel used (estimated if omitted),
    which is required to invert the network output.
    """
    img = np.asarray(image, dtype=np.float64)
    squeeze = img.ndim == 2
    if squeeze:
        img = img[:, :, None]
    if model is None:
        model = estimate_noise(img)
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[:, :, c] = gat_forward(img[:, :, c], float(model.a[c]), float(model.b[c]))
    return (out[:, :, 0] if squeeze else out), model


def from_network_output(normalized: np.ndarray, model: NoiseModel) -> np.ndarray:
    """Invert the VST to bring a network output back to linear light."""
    arr = np.asarray(normalized, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[:, :, None]
    out = np.empty_like(arr)
    for c in range(arr.shape[2]):
        out[:, :, c] = gat_inverse(arr[:, :, c], float(model.a[c]), float(model.b[c]))
    return out[:, :, 0] if squeeze else out
