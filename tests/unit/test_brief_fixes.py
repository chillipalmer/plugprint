import numpy as np
import pytest

from lab.package import load_package, max_input_peak, save_package
from lab.models import FIRModel
from lab.render import RenderError, TargetRef, render
from lab.validate.run import quiet_segments, stability


class _Backend:
    target = TargetRef("benchmark", "test", "1", "benchmark")

    def __init__(self, extra):
        self.extra = extra

    def new_instance(self, sample_rate):
        extra = self.extra

        class Inst:
            reported_latency = 0

            def process_block(self, block):
                return np.concatenate([block, np.zeros(extra, np.float32)])
        return Inst()


def test_oversized_block_is_rejected():
    with pytest.raises(RenderError):
        render(_Backend(1), np.zeros(2048, np.float32), block_size=512)


def test_exact_blocks_render_in_full():
    x = np.random.default_rng(0).standard_normal(2000).astype(np.float32)
    res = render(_Backend(0), x, block_size=512)
    assert res.ok and np.array_equal(res.output, x)


def _cap(headroom):
    return {"id": "cap_test1", "target": {"kind": "benchmark", "ref": "B03", "version": "1",
                                          "provenance": "benchmark"},
            "profile": {"latency_samples": 0, "headroom_ok": headroom}}


@pytest.mark.parametrize("headroom,peak", [(True, 2.0), (False, 1.0)])
def test_declared_peak_matches_validated_range(headroom, peak):
    assert max_input_peak(_cap(headroom)) == peak
    man = save_package(FIRModel(48000, np.ones(4)), capture=_cap(headroom))
    assert load_package(man["id"])[0]["runtime_limits"]["max_input_peak"] == peak


class _Osc:
    """Zero-mean oscillation that never decays: the DC check alone misses it."""
    sample_rate = 1000

    def process(self, x):
        return x + 0.01 * np.sin(np.arange(len(x)) * 0.3)


class _Loud:
    sample_rate = 1000

    def process(self, x):
        return 40.0 * x


class _Clean:
    sample_rate = 1000

    def process(self, x):
        return 0.5 * x


def test_stability_catches_oscillation_and_abnormal_gain():
    osc = stability(_Osc(), 1000, False, seconds=2.0)
    assert not osc["passed"] and osc["dc_drift_fs"] < 1e-4 and osc["tail_rms_fs"] > 1e-3
    loud = stability(_Loud(), 1000, True, seconds=2.0)
    assert not loud["passed"] and loud["peak_fs"] >= 16.0
    assert stability(_Clean(), 1000, True, seconds=2.0)["passed"]


def test_quiet_segments_reported_apart():
    q = quiet_segments([1e-4, 1e-4, 0.3], [-10.0, -12.0, -40.0])
    assert q["count"] == 1 and q["worst_esr"] == pytest.approx(0.3)
    assert quiet_segments([], [])["count"] == 0


def test_refused_second_rate_skips_the_rate_check():
    from lab.measure import MeasureConfig, measure
    from lab.render import RenderUnsupported, open_backend
    from lab.taxonomy import behaviour_profile

    inner = open_backend("benchmark", "B04")

    class FixedRate:
        target = inner.target

        def new_instance(self, sample_rate):
            if sample_rate != 48000:
                raise RenderUnsupported("the plugin refused the process setup")
            return inner.new_instance(sample_rate)

    m = measure(FixedRate(), MeasureConfig.preset("quick"))
    assert "refused" in m.checks["rate"]["unsupported"]
    assert behaviour_profile(m)["rate_dependent"] is False


class _Flaky:
    """Crashes on the first `crashes` instances, then behaves."""
    target = TargetRef("benchmark", "test", "1", "benchmark")

    def __init__(self, crashes):
        self.crashes = crashes

    def new_instance(self, sample_rate):
        from lab.render import RenderCrash
        owner = self

        class Inst:
            reported_latency = 0

            def process_block(self, block):
                if owner.crashes > 0:
                    owner.crashes -= 1
                    raise RenderCrash("plugin host exited: the plugin crashed")
                return block
        return Inst()


def test_crashed_render_is_retried_once_from_a_fresh_instance():
    from lab.render import RenderCrash
    x = np.ones(1000, np.float32)
    res = render(_Flaky(1), x)
    assert res.ok and res.info["retries"] == 1 and np.array_equal(res.output, x)
    with pytest.raises(RenderCrash):
        render(_Flaky(2), x)
    assert render(_Flaky(2), x, retries=2).info["retries"] == 2
