from types import SimpleNamespace

import numpy as np

from lab.fit.refine import blocks_dc
from lab.fit.wh import _masked_fir_ls


def _m(dc, h2):
    return SimpleNamespace(tones={(1000.0, 0.0): {"harmonics": np.array([1.0, h2, 0.0]), "dc": dc}})


def test_blocks_dc_needs_even_distortion_without_dc():
    assert blocks_dc(_m(dc=1e-7, h2=0.05))
    assert not blocks_dc(_m(dc=0.03, h2=0.05))     # memoryless even curve
    assert not blocks_dc(_m(dc=0.0, h2=1e-6))      # no even-order evidence


def test_zero_dc_least_squares_keeps_zero_sum():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(4000) + 0.3
    h = np.r_[1.0, -0.5, 0.2, -0.7]                 # zero DC gain
    y = np.convolve(x, h)[:len(x)]
    data = [(x, y, np.ones_like(x))]
    b = _masked_fir_ls([[x]], data, [np.r_[1.0, np.zeros(7)]], zero_dc=True)[0]
    assert abs(b.sum()) < 1e-12
    np.testing.assert_allclose(b[:4], h, atol=1e-6)


def test_zero_dc_fit_pins_curve_at_zero():
    from lab.fit.wh import WHConfig, fit_wh
    from lab.models import dsp
    rng = np.random.default_rng(3)
    fs = 48000
    x = 0.5 * rng.standard_normal(3 * fs)
    v = np.tanh(3 * (x + 0.2)) - np.tanh(0.6)
    y = v - np.convolve(v, np.ones(64) / 64)[:len(v)]          # crude DC blocker
    cfg = WHConfig(coefs=16, a_taps=8, b_taps=256, fit_seconds=1.0, iterations=0, oversampling=2,
                   zero_dc=True, adapt_knots=False, init="hammerstein")
    m = fit_wh([(x, y, 0)], fs, cfg)
    br = m.branches[0]
    assert abs(br["b"].sum()) < 1e-9
    assert abs(dsp.CubicCurve(br["coef"], br["r"], br["knots"])(np.zeros(1))[0]) < 1e-12
    assert np.max(np.abs(m.process(np.zeros(4096)))) < 1e-9
