"""The plugin host against its self-test plugin.

The self-test plugin reproduces benchmarks B04 and B06 in C++, so hosting it
must give the Python benchmark backend's output to float32 rounding. Skipped
when the host and plugin are not built (see host/CMakeLists.txt).
"""
import os
from pathlib import Path

import numpy as np
import pytest

from lab.render import RenderError, RenderUnsupported, TargetRef, open_backend, render
from lab.render import plugin_backend as pb

ROOT = Path(__file__).resolve().parents[2]


def _bundle():
    env = os.environ.get("PLUGPRINT_SELFTEST_BUNDLE")
    if env:
        return Path(env)
    note = ROOT / "host" / "build" / "selftest_bundle.txt"     # written by the host build
    return Path(note.read_text(encoding="utf-8").strip()) if note.is_file() else None


BUNDLE = _bundle()
pytestmark = pytest.mark.skipif(not (pb.host_binary().is_file() and BUNDLE and BUNDLE.exists()),
                                reason="plugin host or self-test plugin not built")
FS = 48000
CLASSES = {"B04": 0, "B06": 1, "fault": 2}


def backend(kind, **kw):
    return pb.PluginBackend(TargetRef("plugin", f"selftest-{kind}", "1", "benchmark"), BUNDLE,
                            CLASSES[kind], **kw)


def program(n=FS, seed=0):
    rng = np.random.default_rng(seed)
    x = 0.25 * rng.standard_normal(n)
    t = np.arange(n) / FS
    x[n // 2:] = 1.6 * np.sin(2 * np.pi * 997 * t[n // 2:])   # loud enough to clip B06
    return x.astype(np.float32)


def test_lists_the_self_test_effects():
    names = [c["name"] for c in pb.list_effects(BUNDLE)]
    assert names == ["Selftest B04", "Selftest B06", "Selftest Fault"]


def test_reports_latency():
    assert backend("B04").new_instance(FS).reported_latency == 0
    assert backend("B06").new_instance(FS).reported_latency == 56


@pytest.mark.parametrize("ref", ["B04", "B06"])
@pytest.mark.parametrize("block", [32, 512, 4096])
def test_matches_python_benchmark(ref, block):
    x = program()
    want = render(open_backend("benchmark", ref), x, block_size=block, tail=256)
    got = render(backend(ref), x, block_size=block, tail=256)
    assert got.ok and want.ok
    assert np.max(np.abs(got.output.astype(np.float64) - want.output)) <= 1e-6


def test_fresh_instances_are_bit_identical():
    x = program(seed=3)
    a = render(backend("B06"), x).output
    b = render(backend("B06"), x).output
    assert np.array_equal(a, b)


def test_state_round_trip():
    x = program(FS // 2, seed=4)
    inst = backend("B04").new_instance(FS)
    params = {p["title"]: p for p in inst.params()}
    inst.set_param(params["Trim"]["id"], 0.75)          # +6 dB
    state = inst.get_state()
    inst.close()
    trimmed = render(backend("B04", params={params["Trim"]["id"]: 0.75}), x).output
    restored = render(backend("B04", state=state), x).output
    plain = render(backend("B04"), x).output
    assert np.array_equal(trimmed, restored)
    assert np.allclose(restored, plain * 10 ** (6 / 20), atol=1e-6)


def test_stereo_bus_matches_mono():
    x = program(FS // 2, seed=5)
    stereo = backend("B06", channels="stereo")
    inst = stereo.new_instance(FS)
    assert inst.channels == 2
    y = render(stereo, x, instance=inst).output
    assert inst.lr_max_diff == 0.0
    assert np.array_equal(y, render(backend("B06", channels="mono"), x).output)


def test_unsupported_sample_rate_is_refused():
    with pytest.raises(RenderUnsupported, match="process setup"):
        backend("B06").new_instance(44100)


def test_matches_python_benchmark_at_96k():
    x = program(2 * FS, seed=6)
    want = render(open_backend("benchmark", "B06"), x, sample_rate=96000, tail=256)
    got = render(backend("B06"), x, sample_rate=96000, tail=256)
    assert np.max(np.abs(got.output.astype(np.float64) - want.output)) <= 1e-6


def _fault(value, **kw):
    return backend("fault", params={1: value}, **kw)


def test_crash_is_reported_and_next_instance_works():
    with pytest.raises(RenderError, match="crashed"):
        render(_fault(0.34), program(4096))
    assert render(_fault(0.0), program(4096)).ok


def test_hang_times_out():
    with pytest.raises(RenderError, match="timed out"):
        render(_fault(0.67, timeout_s=2.0), program(4096))


def test_non_finite_output_is_counted():
    res = render(_fault(1.0), program(4096))
    assert res.non_finite == 4096 and not res.ok


def test_missing_bundle_is_an_error():
    with pytest.raises(RenderError, match="could not load"):
        pb.list_effects(ROOT / "host" / "no-such-bundle")


def test_full_pipeline_through_the_host():
    """Capture, fit, package and validate the hosted B04, as for a real plugin."""
    from lab.pipeline import run
    report = run("plugin", "selftest-B04", preset="quick", backend=backend("B04"), resume=False)
    assert report["target"]["kind"] == "plugin"
    assert report["verdict"]["outcome"] == "pass", report["verdict"]["reasons"]


@pytest.mark.slow
def test_full_pipeline_through_the_host_nonlinear():
    from lab.pipeline import run
    report = run("plugin", "selftest-B06", preset="full", backend=backend("B06"), resume=False)
    assert report["verdict"]["outcome"] == "pass", report["verdict"]["reasons"]


def test_render_consistency_finds_a_mode_dependent_plugin():
    from lab import consistency
    fault = pb.PluginBackend(TargetRef("plugin", "selftest-fault", "1", "benchmark"), BUNDLE, 2)
    rows = {r["name"]: r for r in consistency.check(fault)["rows"]}
    assert rows["block_small"]["passed"] and rows["block_large"]["passed"]
    assert not rows["mode_realtime"]["passed"] and -21.0 < rows["mode_realtime"]["null_db"] < -19.0
    res = consistency.check(pb.PluginBackend(TargetRef("plugin", "selftest-b04", "1", "benchmark"), BUNDLE, 0))
    assert res["consistent"]
