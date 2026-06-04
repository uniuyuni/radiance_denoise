import numpy as np

from radiance_denoise.denoise import denoise
from radiance_denoise.filters import box_filter
from radiance_denoise.multiscale import (
    atrous_decompose,
    atrous_reconstruct,
    denoise_multiscale_channel,
)
from radiance_denoise.noise_model import estimate_noise
from radiance_denoise.synth import add_colored_noise, smooth_scene, textured_scene
from radiance_denoise.vst import gat_forward, gat_inverse


def test_atrous_reconstruct_exact():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 80))
    bands, base = atrous_decompose(x, levels=4)
    rec = atrous_reconstruct(bands, base)
    assert np.allclose(rec, x, atol=1e-9)


def test_colored_method_beats_vst_on_colored_noise():
    clean = smooth_scene(256, 256)
    a, b = 0.02, 1e-4
    noisy = add_colored_noise(clean, a, b, corr_radius=1, seed=0)
    model = estimate_noise(noisy)
    d_vst = denoise(noisy, strength=1.0, model=model, method="vst")
    d_col = denoise(noisy, strength=1.0, model=model, method="colored")
    mse = lambda x: float(np.mean((x - clean) ** 2))
    assert mse(d_col) < mse(noisy)      # improves on the noisy input
    assert mse(d_col) < mse(d_vst)      # multiscale wins on colored noise


def test_colored_preserves_edges():
    clean = smooth_scene(256, 256)
    noisy = add_colored_noise(clean, 0.02, 1e-4, corr_radius=1, seed=3)
    den = denoise(noisy, strength=1.0, method="colored")
    h, w = clean.shape
    # well inside the embedded +0.35 box: the interior must be preserved (not
    # blurred toward its surroundings), i.e. stay close to ground truth.
    sl = (slice(h // 5 + 8, h // 5 + h // 6 - 8), slice(w // 4 + 8, w // 4 + w // 5 - 8))
    assert abs(float(den[sl].mean()) - float(clean[sl].mean())) < 0.05


def test_adaptive_preserves_texture():
    clean = textured_scene(256, 256)
    noisy = add_colored_noise(clean, 0.02, 1e-4, corr_radius=1, seed=2)
    den_a = denoise(noisy, strength=1.0, method="colored", adaptive=True)
    den_f = denoise(noisy, strength=1.0, method="colored", adaptive=False)

    def tex_energy(x, sl):
        return float((x - box_filter(x, 3))[sl].std())

    h, w = clean.shape
    right = (slice(0, h), slice(w // 2 + 12, w - 4))  # textured half
    left = (slice(0, h), slice(4, w // 2 - 12))       # flat half
    # adaptive keeps more texture than fixed strength in the textured region
    assert tex_energy(den_a, right) > tex_energy(den_f, right)
    # but still denoises the flat region
    assert float(np.std(den_a[left])) < float(np.std(noisy[left]))


def test_coherence_protects_low_contrast_dark_structure():
    h = w = 256
    xx = (np.arange(w)[None, :] / float(w)) * np.ones((h, 1))
    base = np.full((h, w), 0.06)
    pattern = 0.025 * np.sign(np.sin(2 * np.pi * xx * 32))  # faint, ~8px period
    mask = (np.arange(w)[None, :] >= w // 2).astype(float)
    clean = np.clip(base + pattern * mask, 0.01, None)
    a, b = 0.02, 1e-4
    noisy = add_colored_noise(clean, a, b, corr_radius=1, seed=5)

    d = gat_forward(noisy, a, b)
    den_on = gat_inverse(denoise_multiscale_channel(d, strength=1.0, adaptive=True, coherence_gain=3.0), a, b)
    den_off = gat_inverse(denoise_multiscale_channel(d, strength=1.0, adaptive=True, coherence_gain=0.0), a, b)

    def tex(x, sl):
        return float((x - box_filter(x, 3))[sl].std())

    right = (slice(0, h), slice(w // 2 + 12, w - 4))  # faint dark pattern
    left = (slice(0, h), slice(4, w // 2 - 12))        # flat dark
    # cross-scale coherence preserves the low-contrast dark pattern better...
    assert tex(den_on, right) > tex(den_off, right)
    # ...while the flat dark region is still denoised.
    assert float(np.std(den_on[left])) < float(np.std(noisy[left]))


def test_shadow_floor_preserves_dark_detail():
    h = w = 256
    xx = (np.arange(w)[None, :] / float(w)) * np.ones((h, 1))
    base = np.where(np.arange(w)[None, :] < w // 2, 0.05, 0.6) * np.ones((h, 1))
    pattern = 0.02 * np.sign(np.sin(2 * np.pi * xx * 32))
    left_mask = (np.arange(w)[None, :] < w // 2).astype(float)  # dark, faint pattern
    clean = np.clip(base + pattern * left_mask, 0.01, None)
    noisy = add_colored_noise(clean, 0.02, 1e-4, corr_radius=1, seed=7)

    den_soft = denoise(noisy, strength=1.0, method="colored", shadow_floor=0.3)
    den_hard = denoise(noisy, strength=1.0, method="colored", shadow_floor=1.0)

    def tex(x, sl):
        return float((x - box_filter(x, 3))[sl].std())

    left = (slice(0, h), slice(4, w // 2 - 12))         # dark detail
    right = (slice(0, h), slice(w // 2 + 12, w - 4))    # bright flat
    # gentle shadows preserve the faint dark pattern better...
    assert tex(den_soft, left) > tex(den_hard, left)
    # ...while the bright region is still denoised (shadow_floor doesn't touch highlights).
    assert float(np.std(den_soft[right])) < float(np.std(noisy[right]))
