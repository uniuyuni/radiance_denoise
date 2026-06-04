import numpy as np

from radiance_denoise.denoise import denoise
from radiance_denoise.filters import box_filter
from radiance_denoise.nlm import nlm_denoise_channel
from radiance_denoise.synth import add_colored_noise, smooth_scene


def test_nlm_denoises_and_keeps_gradient():
    clean = smooth_scene(160, 160)
    noisy = add_colored_noise(clean, 0.02, 1e-4, corr_radius=1, seed=4)
    den = denoise(noisy, strength=1.0, method="nlm")

    def mse(x):
        return float(np.mean((x - clean) ** 2))

    def lowfreq_err(x):
        return float(np.sqrt(np.mean(box_filter(x - clean, 4) ** 2)))

    assert mse(den) < mse(noisy)              # denoises
    assert lowfreq_err(den) < lowfreq_err(noisy)  # reduces low-frequency mottle (gradient)


def test_nlm_channel_reduces_flat_noise():
    rng = np.random.default_rng(0)
    flat = np.full((96, 96), 0.5) + rng.standard_normal((96, 96)) * 0.1
    out = nlm_denoise_channel(flat, h=1.0)
    assert float(out.std()) < float(flat.std())
    assert abs(float(out.mean()) - 0.5) < 0.02  # mean preserved
