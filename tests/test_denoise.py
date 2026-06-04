import numpy as np

from radiance_denoise.denoise import denoise
from radiance_denoise.precondition import from_network_output, to_network_input


def _noisy_scene(seed=0):
    rng = np.random.default_rng(seed)
    H = W = 256
    yy, xx = np.mgrid[0:H, 0:W] / float(W)
    clean = (0.2 + 0.6 * xx + 0.1 * np.sin(2 * np.pi * yy * 2)).astype(np.float32)
    a, b = 0.01, 1e-4
    sigma = np.sqrt(a * np.clip(clean, 0, None) + b)
    noisy = clean + rng.normal(0, 1, (H, W)).astype(np.float32) * sigma
    noisy = np.clip(noisy, 0.0, None).astype(np.float32)  # radiance is non-negative
    return clean, noisy


def test_vst_reduces_mse():
    clean, noisy = _noisy_scene()
    den = denoise(noisy, strength=1.0, method="vst")
    mse_noisy = float(np.mean((noisy - clean) ** 2))
    mse_den = float(np.mean((den - clean) ** 2))
    assert mse_den < mse_noisy


def test_tier0_reduces_mse():
    clean, noisy = _noisy_scene(1)
    den = denoise(noisy, strength=1.0, method="tier0")
    assert float(np.mean((den - clean) ** 2)) < float(np.mean((noisy - clean) ** 2))


def test_precondition_roundtrip():
    _, noisy = _noisy_scene(2)
    x, model = to_network_input(noisy)
    # identity "network" -> inverse VST must return the original input
    back = from_network_output(x, model)
    assert np.allclose(back, noisy.astype(np.float64), atol=1e-4, rtol=1e-4)
