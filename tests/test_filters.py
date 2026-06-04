import numpy as np

from radiance_denoise.filters import box_filter, guided_self


def test_box_matches_naive():
    rng = np.random.default_rng(0)
    x = rng.random((20, 25))
    r = 2
    out = box_filter(x, r)
    H, W = x.shape
    ref = np.zeros_like(x)
    for i in range(H):
        for j in range(W):
            i0, i1 = max(0, i - r), min(H, i + r + 1)
            j0, j1 = max(0, j - r), min(W, j + r + 1)
            ref[i, j] = x[i0:i1, j0:j1].mean()
    assert np.allclose(out, ref)


def test_guided_preserves_edge_reduces_noise():
    rng = np.random.default_rng(1)
    H = W = 128
    step = np.where(np.arange(W)[None, :] < W // 2, 0.2, 0.8) * np.ones((H, 1))
    noisy = step + rng.normal(0, 0.03, (H, W))
    den = guided_self(noisy, 3, eps=0.03**2)

    left = den[:, : W // 2 - 5]
    left_noisy = noisy[:, : W // 2 - 5]
    assert left.std() < left_noisy.std()  # noise reduced in flat region
    # contrast across the edge is preserved
    assert den[:, : W // 2 - 5].mean() < 0.35
    assert den[:, W // 2 + 5 :].mean() > 0.65
