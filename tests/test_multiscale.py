import numpy as np

from radiance_denoise.multiscale import atrous_decompose, atrous_reconstruct


def test_atrous_reconstruct_exact():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 80))
    bands, base = atrous_decompose(x, levels=4)
    rec = atrous_reconstruct(bands, base)
    assert np.allclose(rec, x, atol=1e-9)


def test_atrous_level_count():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((48, 48))
    bands, base = atrous_decompose(x, levels=3)
    assert len(bands) == 3
    assert base.shape == x.shape
