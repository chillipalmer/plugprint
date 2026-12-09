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
