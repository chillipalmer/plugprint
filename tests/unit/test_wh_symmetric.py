"""A symmetric Wiener-Hammerstein fit makes an odd curve: no even
harmonics, even when the training data's noise would let a free curve
pick some up."""
import numpy as np

from lab.fit.wh import WHConfig, _odd_map, fit_wh, symmetric_unit
from lab.models import dsp


def test_odd_map_and_symmetric_knots():
    M = _odd_map(5)
    c = M @ np.array([0.3, -0.7])
    assert np.allclose(c, -c[::-1]) and c[2] == 0.0
    u = symmetric_unit(np.array([-1.0, -0.5, 0.1, 0.4, 1.0]), 7)
    assert np.allclose(u, -u[::-1]) and np.all(np.diff(u) > 0)


def test_symmetric_fit_has_no_even_harmonics():
    fs = 48000
    rng = np.random.default_rng(5)
    x = 0.5 * rng.standard_normal(fs)
    # an odd target plus a faint even part the symmetric fit must leave out
    y = 0.5 * np.tanh(2.0 * np.convolve(x, [0.6, 0.3, 0.1])[:fs]) + 1e-3 * x ** 2
    cfg = WHConfig(branches=1, coefs=24, a_taps=32, b_taps=64, fit_seconds=2.0, chunk_s=0.5, iterations=5,
                   oversampling=2, init="wiener", symmetric=True)
    model = fit_wh([(x, y, 2048)], fs, cfg)
    br = model.branches[0]
    curve = dsp.CubicCurve(br["coef"], br["r"], br["knots"])
    u = np.linspace(-br["r"], br["r"], 101)
    assert np.allclose(curve(u), -curve(-u), atol=1e-9)
