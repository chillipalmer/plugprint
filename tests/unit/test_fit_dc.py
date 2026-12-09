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
