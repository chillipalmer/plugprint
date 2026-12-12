from types import SimpleNamespace

import numpy as np
from scipy.signal import lfilter

from lab.fit import post as P
from lab.models.dynamic import DynamicCurveModel
from lab.package import load_package, save_package


def _meas(h, align):
    return SimpleNamespace(sweeps={-48.0: np.asarray(h, float), -18.0: np.asarray(h, float)}, align=align)


def _coloured(n=8192, align=100):
    imp = np.zeros(n)
    imp[align] = 1.0
    b, a = [0.7, 0.3], [1.0]                    # a gentle low-pass, minimum phase
    return lfilter(b, a, imp)


def test_flat_or_pre_ringing_responses_get_no_filter():
    flat = np.zeros(8192)
    flat[100] = 0.8
    assert P.fixed_filter(_meas(flat, 100)) is None
    ringing = _coloured()
    ringing[90] = 0.2                           # energy before the alignment point
    assert P.fixed_filter(_meas(ringing, 100)) is None


def test_coloured_response_gives_the_filter():
    post = P.fixed_filter(_meas(_coloured(), 100))
    assert post is not None and len(post) == P.TAPS
    assert np.allclose(post[:2], [0.7, 0.3])


def test_deconvolve_undoes_the_filter():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000)
    post = np.r_[0.7, 0.3, np.zeros(14)]
    back = P.deconvolve(lfilter(post, [1.0], x), post)
    assert np.sqrt(np.mean((back[100:-100] - x[100:-100]) ** 2)) < 1e-3


def _model(post):
    coef = np.zeros((9, 6))
    coef[:8] = 1.0                              # unit gain everywhere
    return DynamicCurveModel(48000, power=2, attack_s=0.005, release_s=0.1, delay=0, r=1.5, level_lo=-80.0,
                             level_hi=0.0, coef=coef, oversampling=1, post=post)


def test_model_applies_the_filter_across_blocks_and_round_trips():
    post = np.r_[0.7, 0.3, np.zeros(30)]
    m = _model(post)
    x = 0.1 * np.random.default_rng(1).standard_normal(4000)
    whole = m.process(x)
    m.reset()
    parts = np.concatenate([m.process_block(x[i:i + 333]) for i in range(0, len(x), 333)])
    assert np.allclose(whole, parts)
    assert np.allclose(whole, lfilter(post, [1.0], _model(None).process(x)))
    cap = {"id": "cap_test1", "target": {"kind": "benchmark", "ref": "B17", "version": "1",
                                         "provenance": "benchmark"}, "profile": {"latency_samples": 0}}
    manifest = save_package(m, capture=cap)
    _, back = load_package(manifest["id"])
    assert np.allclose(back.process(x), whole)


def test_split_parts_multiply_back_and_separate_bass_from_treble():
    from scipy.signal import butter, freqz
    fs = 48000
    imp = np.zeros(P.TAPS)
    imp[0] = 1.0
    bh, ah = butter(1, 8.0, "high", fs=fs)
    bl, al = butter(1, 20000.0, "low", fs=fs)
    h = lfilter(bl, al, lfilter(bh, ah, imp))
    lo, hi = P.split(h, fs)
    f = np.array([5.0, 20.0, 5000.0, 18000.0])
    H = freqz(h, worN=f, fs=fs)[1]
    L = freqz(lo, worN=f, fs=fs)[1]
    Hh = freqz(hi, worN=f, fs=fs)[1]
    assert np.allclose(L * Hh, H, rtol=1e-5, atol=1e-5)
    # bass colour (the high-pass) lands in the input part, treble in the output part
    assert np.allclose(L[2:], 1.0, atol=3e-3)
    assert np.allclose(Hh[:2], 1.0, atol=1e-3)


def test_model_input_filter_across_blocks_and_round_trips():
    pre = np.r_[0.9, 0.1, np.zeros(30)]
    post = np.r_[0.7, 0.3, np.zeros(30)]
    m = _model(None).with_filters(pre, post)
    x = 0.1 * np.random.default_rng(2).standard_normal(4000)
    whole = m.process(x)
    m.reset()
    parts = np.concatenate([m.process_block(x[i:i + 257]) for i in range(0, len(x), 257)])
    assert np.allclose(whole, parts)
    ref = lfilter(post, [1.0], _model(None).process(lfilter(pre, [1.0], x)))
    assert np.allclose(whole, ref)
    cap = {"id": "cap_test2", "target": {"kind": "benchmark", "ref": "B17", "version": "1",
                                         "provenance": "benchmark"}, "profile": {"latency_samples": 0}}
    manifest = save_package(m, capture=cap)
    _, back = load_package(manifest["id"])
    assert np.allclose(back.process(x), whole)


def test_split_keeps_broadband_gain_in_the_output_part():
    from scipy.signal import butter, freqz
    fs = 48000
    imp = np.zeros(P.TAPS)
    imp[0] = 2.4                                # make-up gain
    bh, ah = butter(1, 8.0, "high", fs=fs)
    h = lfilter(bh, ah, imp)
    lo, hi = P.split(h, fs)
    f = np.array([100.0, 1000.0, 10000.0])
    L = freqz(lo, worN=f, fs=fs)[1]
    Hh = freqz(hi, worN=f, fs=fs)[1]
    assert np.allclose(np.abs(L), 1.0, atol=1e-2)       # no false bass shelf before the detector
    assert np.allclose(np.abs(Hh), 2.4, atol=1e-2)
