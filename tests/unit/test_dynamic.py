import numpy as np
import pytest

from lab.models.dynamic import DynamicCurveModel, detector


def model(os_=4, delay=7):
    rng = np.random.default_rng(0)
    return DynamicCurveModel(48000, power=2, attack_s=0.005, release_s=0.12, delay=delay, r=1.5,
                             level_lo=-60.0, level_hi=0.0, coef=rng.standard_normal((11, 6)) * 0.1,
                             oversampling=os_)


@pytest.mark.parametrize("os_", [1, 4])
def test_block_size_does_not_change_output(os_):
    m = model(os_)
    x = 0.5 * np.random.default_rng(1).standard_normal(6000)
    a = m.process(x, block=4096)
    b = m.process(x, block=64)
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_detector_attack_and_release():
    x = np.r_[np.zeros(10), np.ones(2000), np.zeros(2000)]
    e, _ = detector(x, 2, np.exp(-1 / 240), np.exp(-1 / 5760))
    assert e[10 + 240] == pytest.approx(1 - np.exp(-241 / 240), rel=1e-6)
    assert e[-1] < e[2009]


def test_package_round_trip(isolated_data_root):
    from lab.package import load_package, save_package
    m = model()
    cap = {"id": "cap_test1", "target": {"kind": "benchmark", "ref": "B12", "version": "1",
                                         "provenance": "benchmark"}, "profile": {"latency_samples": 0}}
    man = save_package(m, capture=cap)
    _, m2 = load_package(man["id"])
    x = 0.3 * np.random.default_rng(2).standard_normal(3000)
    assert np.array_equal(m.process(x), m2.process(x))


def test_gain_only_fit_finds_a_hard_knee():
    """A hard-knee gain (flat below -20 dB, 4:1 above) at a known detector:
    the level-only gain with a searched corner fits it almost exactly."""
    from lab.fit.dynamic import DynConfig, fit_dynamic
    from lab.models.dynamic import level_db, smoothing
    fs = 8000
    rng = np.random.default_rng(3)
    steps = np.repeat(10 ** (rng.uniform(-40, 0, 40) / 20), fs // 4)
    x = steps * np.sin(2 * np.pi * 137.0 * np.arange(len(steps)) / fs)
    env, _ = detector(x, 2, smoothing(0.005, fs), smoothing(0.12, fs))
    over = np.maximum(level_db(env, 2) + 20.0, 0.0)
    y = x * 10 ** (-0.75 * over / 20)
    start = DynamicCurveModel(fs, power=2, attack_s=0.005, release_s=0.12, delay=0, r=1.0, level_lo=-60.0,
                              level_hi=0.0, coef=np.zeros((9, 24)), oversampling=1)
    cfg = DynConfig(input_coefs=8, level_coefs=24, fit_seconds=8, chunk_s=1.0, context_s=0.5, oversampling=1,
                    gain_only=True)
    m = fit_dynamic([(x, y, 0)], fs, cfg, start=start)
    p = m.process(x)
    assert np.sum((p - y)[fs:] ** 2) / np.sum(y[fs:] ** 2) < 1e-8


@pytest.mark.parametrize("os_", [1, 2])
def test_full_fit_stops_polishing_at_its_time_limit(os_):
    """With no time left the detector grid shrinks to its coarse minimum
    (both detector powers), the polishes and optional searches stop at once,
    and the fit still returns a usable model."""
    import time
    from lab.fit.dynamic import DynConfig, fit_dynamic
    from lab.models.dynamic import level_db, smoothing
    fs = 8000 if os_ == 1 else 48000   # the oversampler needs a real rate
    rng = np.random.default_rng(4)
    steps = np.repeat(10 ** (rng.uniform(-40, 0, 24) / 20), fs // 4)
    x = steps * np.sin(2 * np.pi * 137.0 * np.arange(len(steps)) / fs)
    env, _ = detector(x, 2, smoothing(0.005, fs), smoothing(0.12, fs))
    y = x * 10 ** (-0.75 * np.maximum(level_db(env, 2) + 20.0, 0.0) / 20)
    cfg = DynConfig(input_coefs=8, level_coefs=12, fit_seconds=4, search_seconds=2, chunk_s=1.0,
                    context_s=0.5, oversampling=os_, gain_only=True, time_limit_s=0.0)
    said = []
    t0 = time.monotonic()
    m = fit_dynamic([(x, y, 0)], fs, cfg, progress=said.append)
    from lab.fit.dynamic import GRID_MIN_POINTS
    assert any("stopped at the time limit" in s for s in said)
    assert any(f"grid stopped at {GRID_MIN_POINTS} of" in s for s in said)
    assert {s.split("power ")[1][0] for s in said if s.startswith("dynamic polish candidate")} == {"1", "2"}
    assert not any(s.startswith("dynamic keeps the grid detector") for s in said)
    assert any("level knots skipped at the time limit" in s for s in said)
    assert np.all(np.isfinite(m.process(x)))
    assert time.monotonic() - t0 < 60
