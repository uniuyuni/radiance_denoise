"""Optional EXR I/O helpers (require OpenImageIO).

Kept separate so the core (noise_model / vst / filters / denoise) stays pure
numpy and testable without OpenImageIO installed.
"""

from __future__ import annotations

import numpy as np


def read_exr(path) -> np.ndarray:
    """Read an EXR as an (H, W, C) float32 array."""
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(f"cannot open {path}: {oiio.geterror()}")
    try:
        px = inp.read_image(format=oiio.FLOAT)
    finally:
        inp.close()
    if px is None:
        raise RuntimeError(f"cannot read {path}")
    arr = np.asarray(px, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return arr


def write_exr(path, image: np.ndarray) -> None:
    """Write an (H, W) or (H, W, C) array to an EXR (float32)."""
    import OpenImageIO as oiio

    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        img = img[:, :, None]
    h, w, c = img.shape
    spec = oiio.ImageSpec(w, h, c, oiio.FLOAT)
    out = oiio.ImageOutput.create(str(path))
    if out is None:
        raise RuntimeError(f"cannot create {path}: {oiio.geterror()}")
    out.open(str(path), spec)
    out.write_image(np.ascontiguousarray(img))
    out.close()
