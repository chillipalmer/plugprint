import numpy as np

from lab.fit.bias import BiasConfig, fit_bias
from lab.models import BiasCurveModel, model_from_parts
from lab.models import dsp


def _target(fs, oversampling=2):
    """A soft clipper whose bias follows a 30 ms envelope, built from the
    model family itself with an exact curve."""
    r = 3.0
    t = dsp.knots(24, r)
    g = np.array([t[j + 1:j + 4].mean() for j in range(24)])
    return BiasCurveModel(fs, power=1, attack_s=0.03, release_s=0.03, delay=0, r=r, curve=np.tanh(2.0 * g),
                          level_lo=0.0, level_hi=1.0, bias=np.linspace(0.0, 0.5, 8),
                          offset=-np.tanh(2.0 * np.linspace(0.0, 0.5, 8)), oversampling=oversampling)


def test_bias_fit_recovers_a_moving_operating_point():
    fs = 48000
    rng = np.random.default_rng(2)
    n = 2 * fs
    env = 0.05 + 0.6 * np.abs(np.sin(2 * np.pi * 1.5 * np.arange(n) / fs))
    x = env * rng.standard_normal(n).clip(-3, 3) / 2
    truth = _target(fs)
    y = truth.process(x)
    cfg = BiasConfig(curve_coefs=24, level_coefs=8, fit_seconds=2.0, chunk_s=1.0, context_s=0.2,
                     oversampling=2, iterations=10)
    m = fit_bias([(x, y, 0)], fs, cfg, start=truth)
    pred = m.process(x)
    assert np.sum((pred - y) ** 2) / np.sum(y ** 2) < 1e-4


def test_bias_model_round_trips_and_streams():
    fs = 48000
    m = _target(fs)
    x = 0.4 * np.random.default_rng(1).standard_normal(5000)
    whole = m.process(x)
    m.reset()
    parts = np.concatenate([m.process_block(x[i:i + 777]) for i in range(0, len(x), 777)])
    np.testing.assert_allclose(parts, whole, atol=1e-12)
    clone = model_from_parts("bias_curve", fs, m.config(), m.tensors())
    np.testing.assert_allclose(clone.process(x), whole, atol=1e-12)
