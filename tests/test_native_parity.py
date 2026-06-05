import numpy as np
import pytest

from radiance_denoise.denoise import denoise
from radiance_denoise.native import HAVE_NATIVE, denoise_native, metal_available

pytestmark = pytest.mark.skipif(not HAVE_NATIVE, reason="native extension not built")


def _scene(seed=0, H=192, W=192):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W] / float(W)
    base = 0.15 + 0.5 * xx + 0.1 * np.sin(2 * np.pi * yy * 2)
    clean = np.stack([base, base * 0.85, base * 0.7], axis=2).astype(np.float32)
    sigma = np.sqrt(0.01 * np.clip(clean, 0, None) + 1e-4)
    return np.clip(clean + rng.normal(0, 1, clean.shape).astype(np.float32) * sigma, 0, None)


def test_native_matches_numpy_reference():
    noisy = _scene()
    white = float(np.percentile(noisy[:, :, :3].mean(2), 99.5)) + 1e-8
    ref = denoise(noisy, method="lr", luminance=50, color=50, gamma=2.2, white=white)
    # subsample=1 -> exact guided filter, must match the numpy reference closely.
    nat = denoise_native(noisy, luminance=50, color=50, gamma=2.2, white=white,
                         device="cpu", subsample=1)

    assert nat.shape == ref.shape
    assert nat.dtype == np.float32
    assert np.isfinite(nat).all()
    assert (nat >= 0).all()

    # float32 native vs float64 numpy: allow a small relative difference.
    denom = np.abs(ref).mean() + 1e-6
    rel = np.abs(nat.astype(np.float64) - ref.astype(np.float64)).mean() / denom
    assert rel < 1e-2, f"relative mean diff {rel:.2e} too large"


def test_native_auto_falls_back_to_cpu():
    noisy = _scene(1)
    out = denoise_native(noisy, device="auto")  # no GPU yet -> CPU
    assert out.shape == noisy.shape
    assert np.isfinite(out).all()


def test_native_grayscale():
    noisy = _scene(2)[:, :, 0].copy()
    out = denoise_native(noisy, device="cpu")
    assert out.shape == noisy.shape
    assert np.isfinite(out).all()
    assert (out >= 0).all()


@pytest.mark.skipif(not metal_available(), reason="no Metal GPU")
def test_metal_matches_cpu():
    noisy = _scene(3)
    white = float(np.percentile(noisy[:, :, :3].mean(2), 99.5)) + 1e-8
    cpu = denoise_native(noisy, white=white, device="cpu", subsample=1)  # exact
    gpu = denoise_native(noisy, white=white, device="metal", subsample=1)  # exact
    assert gpu.shape == cpu.shape
    assert gpu.dtype == np.float32
    assert np.isfinite(gpu).all()
    assert (gpu >= 0).all()
    rel = np.abs(gpu.astype(np.float64) - cpu.astype(np.float64)).mean() / (np.abs(cpu).mean() + 1e-6)
    assert rel < 5e-3, f"GPU vs CPU rel mean diff {rel:.2e} too large"


@pytest.mark.skipif(not metal_available(), reason="no Metal GPU")
def test_metal_auto_selected():
    # When a GPU is present, device='auto' should route to Metal (== explicit metal).
    noisy = _scene(4)
    white = float(np.percentile(noisy[:, :, :3].mean(2), 99.5)) + 1e-8
    auto = denoise_native(noisy, white=white, device="auto")
    metal = denoise_native(noisy, white=white, device="metal")
    assert np.array_equal(auto, metal)
