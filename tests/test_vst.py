import numpy as np

from radiance_denoise.vst import gat_forward, gat_inverse


def test_roundtrip_noise_free():
    rng = np.random.default_rng(0)
    z = rng.uniform(0.01, 4.0, size=(64, 64))
    for a, b in [(0.01, 1e-4), (0.005, 0.0), (0.0, 2e-3)]:
        d = gat_forward(z, a, b)
        zi = gat_inverse(d, a, b)
        assert np.allclose(zi, z, atol=1e-6, rtol=1e-5)


def test_forward_stabilizes_variance():
    rng = np.random.default_rng(1)
    a, b = 0.02, 1e-4
    # samples at very different intensities have very different raw noise std,
    # but in the VST domain their std should be ~1.
    out_std = []
    for level in (0.1, 1.0, 3.0):
        noise = rng.normal(0, np.sqrt(a * level + b), size=200000)
        d = gat_forward(level + noise, a, b)
        out_std.append(d.std())
    out_std = np.array(out_std)
    assert np.all(np.abs(out_std - 1.0) < 0.15)
