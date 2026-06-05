import numpy as np

from radiance_denoise.noise_model import NoiseModel
from radiance_denoise.stacking import merge, register, shift_image, stack
from radiance_denoise.synth import add_colored_noise, smooth_scene, textured_scene


def test_register_aligns_known_shift():
    rng = np.random.default_rng(0)
    ref = rng.random((128, 128))  # non-periodic -> clean phase-correlation peak
    for dy_in, dx_in in [(5, -3), (-4, 2), (7, 0)]:
        img, _ = shift_image(ref, dy_in, dx_in)
        dy, dx = register(ref, img)
        aligned, _ = shift_image(img, dy, dx)
        inner = (slice(12, -12), slice(12, -12))
        assert np.mean(np.abs(aligned[inner] - ref[inner])) < 1e-6, (dy_in, dx_in, dy, dx)


def test_merge_reduces_noise_sqrt_n():
    rng = np.random.default_rng(0)
    flat = np.full((96, 96), 0.5)
    frames = [flat + rng.standard_normal((96, 96)) * 0.1 for _ in range(16)]
    merged, n_eff = merge(frames, align=False, kappa=None)
    assert float(merged.std()) < 0.04          # ~ 0.1 / sqrt(16) = 0.025
    assert abs(float(merged.mean()) - 0.5) < 0.01
    assert np.allclose(n_eff, 16)


def test_merge_rejects_outlier():
    rng = np.random.default_rng(1)
    base = np.full((64, 64), 0.3)
    model = NoiseModel(a=np.array([0.0]), b=np.array([1e-4]))
    frames = [base + rng.standard_normal((64, 64)) * 0.01 for _ in range(8)]
    frames[3][20, 20] = 5.0  # hot pixel / moving object in one frame
    merged, _ = merge(frames, model=model, align=False, kappa=3.0)
    assert merged[20, 20] < 0.5  # outlier rejected, not averaged in


def test_stack_improves_psnr():
    clean = smooth_scene(128, 128)
    frames = [add_colored_noise(clean, 0.02, 1e-4, corr_radius=1, seed=s) for s in range(8)]
    model = NoiseModel(a=np.array([0.02]), b=np.array([1e-4]))
    out = stack(frames, model=model, align=False, post_denoise=True, luminance=30, color=30)

    def mse(x):
        return float(np.mean((x - clean) ** 2))

    assert mse(out) < mse(frames[0])
