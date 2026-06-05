"""Thin Python entry point to the native (C++/OpenMP, GPU planned) denoiser.

Python is the entry point only; all compute is in ``native/`` (see denoise.hpp).
Build it with ``pixi run build-native``. If the extension isn't built, callers
get a clear error (or use the pure-numpy ``radiance_denoise.denoise`` reference).
"""

from __future__ import annotations

import numpy as np

try:
    from . import _native as _ext  # compiled pybind11 module
    HAVE_NATIVE = True
except Exception:  # pragma: no cover - depends on build
    _ext = None
    HAVE_NATIVE = False


def metal_available() -> bool:
    return bool(_ext.metal_available()) if _ext is not None else False


def denoise_native(
    image: np.ndarray,
    luminance: float = 50.0,
    color: float = 50.0,
    gamma: float = 2.2,
    white: float | None = None,
    device: str = "auto",
    subsample: int = 4,
) -> np.ndarray:
    """Perceptual-space, edge-aware denoise via the native core. Linear in/out.

    ``device``: ``"auto"`` (GPU if available else CPU), ``"cpu"``, or
    ``"metal"``/``"gpu"``. ``subsample``: fast guided filter ratio (1 = exact,
    matches the numpy reference; >1 is faster with full-res edges preserved).
    Mirrors ``radiance_denoise.denoise(method="lr")``.
    """
    if _ext is None:
        raise RuntimeError(
            "native extension not built — run 'pixi run build-native' "
            "(or use radiance_denoise.denoise(method='lr') for the numpy reference)"
        )
    arr = np.ascontiguousarray(image, dtype=np.float32)
    return _ext.denoise(arr, float(luminance), float(color), float(gamma), white, device,
                        int(subsample))
