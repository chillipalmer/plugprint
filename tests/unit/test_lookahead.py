import numpy as np
import pytest

from lab.models.lookahead import LookaheadGainModel, peak_levels, smooth_gain


def model(lookahead=16, window=16):
    rng = np.random.default_rng(0)
    return LookaheadGainModel(48000, lookahead=lookahead, window=window, attack_s=0.0005, release_s=0.05,
                              level_lo=-40.0, level_hi=6.0, coef=1.0 - 0.1 * np.abs(rng.standard_normal(12)))


@pytest.mark.parametrize("la,w", [(0, 0), (16, 16), (40, 0)])
def test_block_size_does_not_change_output(la, w):
    m = model(la, w)
    x = 0.8 * np.random.default_rng(1).standard_normal(6000)
    np.testing.assert_allclose(m.process(x, block=4096), m.process(x, block=7), atol=1e-14)


def test_latency_is_the_lookahead():
    m = model(23, 0)
    assert m.latency == 23
    x = np.zeros(200)
    x[50] = 1e-3          # quiet: no gain change, a plain delay
    y = m.process(x)
    assert np.argmax(np.abs(y)) == 73


def test_peak_window_sees_ahead():
    x = np.zeros(100)
    x[60] = 1.0
    lv = peak_levels(x, 10)
    assert lv[59] < -100 and lv[60] == pytest.approx(0.0) and lv[70] == pytest.approx(0.0) and lv[71] < -100


def test_instant_attack_and_release():
    G = np.r_[np.ones(10), 0.5 * np.ones(5), np.ones(100)]
    g, ks, _ = smooth_gain(G, 0.0, np.exp(-1 / 20))
    assert g[10] == 0.5 and g[14] == 0.5
    assert g[15 + 19] == pytest.approx(1 - 0.5 * np.exp(-20 / 20), rel=1e-9)


def test_package_round_trip(isolated_data_root):
    from lab.package import load_package, save_package
    m = model()
    cap = {"id": "cap_test1", "target": {"kind": "benchmark", "ref": "B14", "version": "1",
                                         "provenance": "benchmark"}, "profile": {"latency_samples": 0}}
    man = save_package(m, capture=cap)
    _, m2 = load_package(man["id"])
    x = 0.9 * np.random.default_rng(2).standard_normal(3000)
    assert np.array_equal(m.process(x), m2.process(x))


@pytest.mark.slow
def test_fit_recovers_a_lookahead_limiter():
    """B14's limiter, aligned at its reported latency: the fit finds the
    lookahead, the window and the release, and matches held-out material."""
    from benchmarks.processors.core import B14LookaheadLimiter
    from lab.fit.lookahead import LookaheadConfig, fit_lookahead
    fs = 48000

    def pair(seed, n=4 * fs):
        r = np.random.default_rng(seed)
        x = r.standard_normal(n) * np.repeat(10 ** (r.uniform(-30, 8, n // 2400) / 20), 2400) * 0.3
        y = B14LookaheadLimiter(fs).process(x)
        return x, np.r_[y[64:], np.zeros(64)]

    pairs = [(*pair(s), 0) for s in range(6)]
    m = fit_lookahead(pairs, fs, LookaheadConfig(lookahead_hint=59))
    assert (m.lookahead, m.window) == (64, 64)
    assert m.release_s == pytest.approx(0.05, rel=0.02)
    x, y = pair(99)
    p = m.process(x)
    yd = np.r_[np.zeros(64), y][:len(y)]
    assert np.sum((yd - p)[fs:] ** 2) / np.sum(yd[fs:] ** 2) < 1e-5
