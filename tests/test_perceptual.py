import numpy as np

from radiance_denoise.denoise import denoise
from radiance_denoise.perceptual import denoise_perceptual, from_perceptual, to_perceptual


def _color_scene(seed=0):
    rng = np.random.default_rng(seed)
    H = W = 192
    yy, xx = np.mgrid[0:H, 0:W] / float(W)
    base = 0.15 + 0.5 * xx + 0.1 * np.sin(2 * np.pi * yy * 2)
    clean = np.stack([base * 1.0, base * 0.85, base * 0.7], axis=2).astype(np.float32)
    a, b = 0.01, 1e-4
    sigma = np.sqrt(a * np.clip(clean, 0, None) + b)
    noisy = np.clip(clean + rng.normal(0, 1, clean.shape).astype(np.float32) * sigma, 0.0, None)
    return clean, noisy.astype(np.float32)


def test_perceptual_roundtrip_identity():
    rng = np.random.default_rng(3)
    lin = rng.uniform(0.0, 4.0, (32, 32, 3)).astype(np.float64)
    back = from_perceptual(to_perceptual(lin, white=1.3, gamma=2.2), white=1.3, gamma=2.2)
    assert np.allclose(back, lin, atol=1e-6)


def test_perceptual_reduces_mse():
    clean, noisy = _color_scene()
    den = denoise_perceptual(noisy, luminance=50, color=50)
    assert float(np.mean((den - clean) ** 2)) < float(np.mean((noisy - clean) ** 2))


def test_perceptual_linear_out_nonnegative_finite():
    _, noisy = _color_scene(1)
    out = denoise(noisy, luminance=50, color=50)
    assert out.shape == noisy.shape
    assert out.dtype == noisy.dtype
    assert np.isfinite(out).all()
    assert (out >= 0.0).all()


def test_jensen_gap_perceptual_is_denser_in_shadows():
    """The reason we denoise in perceptual space: for a noisy shadow patch the
    concave display gamma makes averaging-then-gamma (linear-space denoise) come
    out *brighter/thinner* than gamma-then-averaging (perceptual-space denoise).
    This Jensen gap is exactly the 'washed out shadows' the user reported."""
    rng = np.random.default_rng(7)
    white, gamma = 1.0, 2.2
    const = 0.05  # a deep shadow
    vals = np.clip(const + rng.normal(0, 0.03, 200000), 0.0, None)

    def g(x):
        return (np.clip(x, 0, None) / white) ** (1.0 / gamma)

    linear_then_gamma = g(vals.mean())  # denoise (mean) in linear, then display
    gamma_then_denoise = g(vals).mean()  # denoise (mean) in perceptual space
    assert gamma_then_denoise < linear_then_gamma  # perceptual stays denser/darker


def test_strength_sliders_are_monotone():
    """luminance/color must meter the amount of noise removed across 0..100 (a
    plain blend), not saturate immediately. Residual noise should fall as the
    slider rises, and 0 should be a near-passthrough."""
    _, noisy = _color_scene(9)

    def residual(out):  # std of a Laplacian high-pass (noise proxy)
        hp = out[1:-1, 1:-1] - 0.25 * (
            out[:-2, 1:-1] + out[2:, 1:-1] + out[1:-1, :-2] + out[1:-1, 2:]
        )
        return float(hp.std())

    rin = residual(noisy)
    r0 = residual(denoise_perceptual(noisy, luminance=0, color=0))
    r25 = residual(denoise_perceptual(noisy, luminance=25, color=25))
    r75 = residual(denoise_perceptual(noisy, luminance=75, color=75))
    assert abs(r0 - rin) < 0.02 * rin + 1e-6   # 0 ~ passthrough
    assert r75 < r25 < r0                       # more slider -> less noise


def test_perceptual_preserves_edge():
    rng = np.random.default_rng(5)
    H = W = 128
    clean = np.where(np.mgrid[0:H, 0:W][1] < W // 2, 0.2, 1.0).astype(np.float32)
    clean = np.repeat(clean[:, :, None], 3, axis=2)
    noisy = np.clip(clean + rng.normal(0, 0.03, clean.shape).astype(np.float32), 0, None)
    den = denoise_perceptual(noisy, luminance=50, color=50)
    # edge contrast (right mean - left mean) must be largely retained
    left, right = den[:, : W // 2 - 4].mean(), den[:, W // 2 + 4 :].mean()
    assert (right - left) > 0.7 * (1.0 - 0.2)
