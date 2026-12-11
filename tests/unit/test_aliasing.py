import numpy as np
import pytest

from lab.models import dsp


SPECS = [lambda: dsp.KaiserSpec(48000, 2, 8, 60.0), lambda: dsp.KaiserSpec(48000, 4, 16, 80.0),
         lambda: dsp.IdentitySpec()]


@pytest.mark.parametrize("make", SPECS)
def test_offline_adjoints_and_streaming_match(make):
    spec = make()
    rng = np.random.default_rng(0)
    n = 300
    x, g = rng.standard_normal(n), rng.standard_normal(spec.factor * n)
    assert np.dot(dsp.up(x, spec), g) == pytest.approx(np.dot(x, dsp.up_adjoint(g, spec)), rel=1e-12)
    v, h = rng.standard_normal(spec.factor * n), rng.standard_normal(n)
    assert np.dot(dsp.down(v, spec), h) == pytest.approx(np.dot(v, dsp.down_adjoint(h, spec, len(v))), rel=1e-12)
    fn = lambda u: np.tanh(3 * u)
    st = dsp.make_stream(spec, fn)
    y = np.concatenate([st(x[i:i + 37]) for i in range(0, n, 37)])
    np.testing.assert_allclose(y, dsp.down(fn(dsp.up(x, spec)), spec), atol=1e-13)


def test_kaiser_latency_is_taps_per_phase():
    assert dsp.KaiserSpec(48000, 2, 8, 60.0).latency == 8
    assert dsp.make_spec(48000, 1, None).latency == 0


def _wh():
    from lab.models.wh import WHModel
    rng = np.random.default_rng(1)
    br = {"a": np.r_[1.0, 0.1 * rng.standard_normal(7)], "coef": np.tanh(np.linspace(-3, 3, 16)), "r": 1.5,
          "b": np.r_[1.0, 0.1 * rng.standard_normal(7)]}
    return WHModel(48000, [br])


def test_variant_round_trips_through_a_package(isolated_data_root):
    from lab.package import load_package, save_package
    v = _wh().variant(2, {"kind": "kaiser", "taps_per_phase": 8, "stop_db": 60.0})
    assert v.latency == 8
    cap = {"id": "cap_test1", "target": {"kind": "benchmark", "ref": "B16", "version": "1",
                                         "provenance": "benchmark"}, "profile": {"latency_samples": 8}}
    man = save_package(v, capture=cap)
    _, v2 = load_package(man["id"])
    x = 0.8 * np.random.default_rng(2).standard_normal(4000)
    assert np.array_equal(v.process(x), v2.process(x))


def test_base_rate_variant_aliases_and_clean_one_does_not():
    from lab.fit.aliasing import FLOOR_DBC
    from lab.analysis import core as A
    fs, n, k = 48000, 8192, 1100         # 6.4 kHz: the 5th harmonic, 32 kHz, folds to 16 kHz
    x = 0.9 * np.sin(2 * np.pi * k * np.arange(n + 4096) / n)
    m = _wh()
    for model, aliased in ((m.variant(1, {"kind": "none"}), True), (m, False)):
        y = model.process(x)
        seg = y[2048 + model.latency:2048 + model.latency + n]
        fold = A.analyse_tone(seg, x[2048:2048 + n], k)["fold_db"]
        assert (fold > FLOOR_DBC) == aliased, fold


def test_authentic_row_needs_a_match_and_enhanced_row_only_a_ceiling():
    from types import SimpleNamespace
    from lab.validate.compare import _added_alias, _alias_match
    from lab.validate.thresholds import CLONE
    t = SimpleNamespace(tones={(1000.0, 0.0): {"fold_db": -40.0}, (5000.0, 0.0): {"fold_db": -130.0}})
    quiet = SimpleNamespace(tones={(1000.0, 0.0): {"fold_db": -120.0}, (5000.0, 0.0): {"fold_db": -130.0}})
    same = SimpleNamespace(tones={(1000.0, 0.0): {"fold_db": -41.0}, (5000.0, 0.0): {"fold_db": -125.0}})
    assert not _alias_match(t, quiet, CLONE)["passed"]
    assert _alias_match(t, same, CLONE)["passed"]
    assert _added_alias(t, quiet, CLONE, "nonlinear")["passed"]
