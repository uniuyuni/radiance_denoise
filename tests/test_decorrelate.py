import numpy as np

from radiance_denoise.denoise import denoise
from radiance_denoise.synth import add_colored_noise, smooth_scene


def _color_noisy(h=128, w=128):
    gray = smooth_scene(h, w)
    clean = np.repeat(gray[:, :, None], 3, axis=2)  # achromatic
    noisy = np.empty_like(clean)
    for c in range(3):
        noisy[:, :, c] = add_colored_noise(clean[:, :, c], 0.02, 1e-4, corr_radius=1, seed=c)
    return clean, noisy


def _chroma_std(x):
    return float((x - x.mean(2, keepdims=True)).std())


def test_decorrelate_cuts_chroma_noise():
    clean, noisy = _color_noisy()
    pc = denoise(noisy, method="colored", decorrelate=False)
    dc = denoise(noisy, method="colored", decorrelate=True)
    # decorrelated denoising removes channel-independent (color) noise much harder
    assert _chroma_std(dc) < _chroma_std(pc)


def test_decorrelate_improves_psnr_on_achromatic():
    clean, noisy = _color_noisy()
    pc = denoise(noisy, method="colored", decorrelate=False)
    dc = denoise(noisy, method="colored", decorrelate=True)

    def mse(x):
        return float(np.mean((x - clean) ** 2))

    assert mse(dc) < mse(pc)


def test_decorrelate_noop_on_grayscale():
    # 2D input has no channels to decorrelate; must still run and denoise.
    gray = smooth_scene(96, 96)
    noisy = add_colored_noise(gray, 0.02, 1e-4, corr_radius=1, seed=1)
    den = denoise(noisy, method="colored")  # decorrelate defaults True but C<3
    assert float(np.mean((den - gray) ** 2)) < float(np.mean((noisy - gray) ** 2))
