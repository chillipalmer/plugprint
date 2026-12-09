import numpy as np
import pytest

from benchmarks import api, truth
from lab.render import open_backend, render

FS = 48000
ALL = api.available()


def noise(n, seed=0, level=0.25):
    return (level * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


@pytest.mark.parametrize("ref", ALL)
def test_block_size_never_changes_output(ref):
    if ref == "N01":
        pytest.skip("stochastic by design")
    x = noise(12000)
    b = open_backend("benchmark", ref)
    assert np.array_equal(render(b, x, block_size=512).output, render(b, x, block_size=61).output)


@pytest.mark.parametrize("ref", [r for r in ALL if r != "N01"])
def test_deterministic_from_fresh_instance(ref):
    x = noise(8000, seed=3)
    b = open_backend("benchmark", ref)
    assert np.array_equal(render(b, x).output, render(b, x).output)


def test_noise_control_is_stochastic():
    b = open_backend("benchmark", "N01")
    x = noise(8000)
    d = render(b, x).output - render(b, x).output
    assert 20 * np.log10(np.std(d) / np.std(x)) > -40


def test_modulated_delay_is_time_varying():
    b = open_backend("benchmark", "N02")
    x = noise(24000)
    pad = 9000
    a = render(b, x).output
    c = render(b, np.concatenate([np.zeros(pad, np.float32), x])).output[pad:]
    assert np.max(np.abs(a - c)) > 0.1


@pytest.mark.parametrize("ref", ["B01", "B02", "B03", "B04", "B05"])
def test_linear_benchmarks_match_analytic_response(ref):
    n = 1 << 15
    imp = np.zeros(n, np.float32)
    imp[0] = 1.0
    h = render(open_backend("benchmark", ref), imp).output.astype(float)
    f = np.linspace(20, 20000, 200)
    measured = np.array([np.sum(h * np.exp(-2j * np.pi * fi * np.arange(n) / FS)) for fi in f])
    expected = truth.frequency_response(ref, f)
    assert np.max(np.abs(measured - expected) / np.abs(expected)) < 1e-6


@pytest.mark.parametrize("ref", ["B06", "B07", "B08"])
@pytest.mark.parametrize("amp", [0.05, 0.5, 1.0])
def test_static_benchmarks_match_analytic_harmonics(ref, amp):
    n, k = 16384, 341
    f0 = k * FS / n
    t = np.arange(FS + n)
    x = (amp * np.sin(2 * np.pi * f0 * t / FS)).astype(np.float32)
    lat = truth.info(ref)["latency"]
    y = render(open_backend("benchmark", ref), x).output.astype(float)[-n:]
    xin = x[len(x) - n - lat:len(x) - lat].astype(float)
    ref_phase = np.fft.rfft(xin)[k] / abs(np.fft.rfft(xin)[k])
    spec = np.fft.rfft(y) / (n / 2)
    measured = np.array([spec[k * m] / ref_phase ** m for m in range(1, 10)])
    expected = truth.harmonics(ref, float(np.float32(amp)), f0)
    big = np.abs(expected) > abs(expected[0]) * 1e-5   # above -100 dBc
    err_db = 20 * np.log10(np.abs(measured[big]) / np.abs(expected[big]))
    assert np.max(np.abs(err_db)) < 0.01
    assert np.max(np.abs(np.degrees(np.angle(measured[big] / expected[big])))) < 0.01


def test_reported_latency_is_exposed_but_may_be_wrong():
    assert api.create("B02", FS).reported_latency == 0
    assert truth.info("B02")["latency"] == 37


def test_unknown_benchmark_rejected():
    with pytest.raises(KeyError):
        open_backend("benchmark", "B99")
    with pytest.raises(ValueError):
        open_backend("plugin", "anything")
