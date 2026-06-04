import numpy as np

from radiance_denoise.noise_model import estimate_noise


def test_recover_variance():
    rng = np.random.default_rng(0)
    H = W = 512
    yy, xx = np.mgrid[0:H, 0:W] / float(max(H, W))
    # smooth, locally-flat signal in [0.1, 0.9]
    signal = 0.1 + 0.8 * (0.5 + 0.5 * np.sin(2 * np.pi * xx * 1.5) * np.cos(2 * np.pi * yy * 1.2))
    a_true, b_true = 0.01, 1e-4
    sigma = np.sqrt(a_true * signal + b_true)
    noisy = signal + rng.normal(0, 1, (H, W)) * sigma

    model = estimate_noise(noisy)
    for intensity in (0.3, 0.7):
        v_pred = model.a[0] * intensity + model.b[0]
        v_true = a_true * intensity + b_true
        assert 0.5 * v_true < v_pred < 1.8 * v_true, (intensity, v_pred, v_true)


def test_multichannel_shape():
    rng = np.random.default_rng(2)
    img = 0.5 + rng.normal(0, 0.02, (128, 128, 3))
    model = estimate_noise(img)
    assert model.channels == 3
    assert model.a.shape == (3,) and model.b.shape == (3,)
