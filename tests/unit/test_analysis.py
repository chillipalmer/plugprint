import math

import numpy as np
from scipy import signal

from lab.analysis import core as A
from lab.signals import generate

FS = 48000


def test_latency_from_impulse_response():
    h = np.zeros(200)
    h[37:40] = [0.2, 0.5, 0.3]
    assert A.estimate_latency(h) == 37
    b, a = signal.butter(1, 2000, fs=FS)       # peak at n=1, onset at n=0
    imp = np.zeros(100)
    imp[0] = 1
    assert A.estimate_latency(signal.lfilter(b, a, imp)) == 0


def test_impulse_response_and_response_match_filter():
    b, a = signal.butter(2, 1000, fs=FS)
    x = generate("s", "exp_sweep", {"f0": 5.0, "f1": 23500.0, "seconds": 4.0, "peak_dbfs": -18.0}).samples
    y = signal.lfilter(b, a, np.concatenate([x, np.zeros(FS)]))
    h = A.impulse_response(x, y, 1 << 14)
    f = np.array([50.0, 1000.0, 10000.0])
    got = A.response(h, f, FS)
    want = signal.freqz(b, a, f, fs=FS)[1]
    assert np.max(np.abs(A.db(got) - A.db(want))) < 0.01


def test_tone_analysis_recovers_harmonics():
    n, k = 16384, 341
    t = np.arange(n)
    x = 0.5 * np.sin(2 * math.pi * k * t / n)
    y = x + 0.01 * np.sin(2 * math.pi * 3 * k * t / n + 0.3) + 0.002
    res = A.analyse_tone(y, x, k)
    assert abs(abs(res["harmonics"][2]) - 0.01) < 1e-9
    assert abs(res["dc"] - 0.002) < 1e-9
    assert abs(A.thd_db(res["harmonics"]) - 20 * math.log10(0.01 / 0.5)) < 1e-6


def test_null_and_esr():
    a = np.sin(np.arange(1000) / 7)
    assert A.null_db(a, a) == -math.inf
    assert abs(A.null_db(a, 0.9 * a) - 20 * math.log10(0.1)) < 1e-9
    assert abs(A.esr(a, 0.9 * a) - 0.01) < 1e-12


def test_transfer_curve_and_hysteresis():
    x = np.sin(2 * math.pi * np.arange(4800) / 960)
    curve = A.transfer_curve(x, np.tanh(x))
    ok = ~np.isnan(curve["rising"])
    assert np.max(np.abs(curve["rising"][ok] - np.tanh(curve["input"][ok]))) < 0.01


def test_step_timing():
    fs = 1000
    g = np.concatenate([np.zeros(500), -6 * (1 - np.exp(-np.arange(1000) / 50.0))])
    t = A.step_timing(g, 500, fs, 1000)
    assert abs(t["tau_s"] - 0.05) < 0.002 and abs(t["change_db"] + 6) < 0.01
