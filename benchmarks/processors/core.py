"""The benchmark processors B01 to B17 and negative controls N01 and N02.

Each processor works in float64 internally and keeps all state between
blocks. Nonlinear stages run inside a 16x streaming oversampler, which adds a
fixed, exact latency of 56 base-rate samples.
"""
from __future__ import annotations

import math

import numpy as np

from . import dsp

OVERSAMPLE = 16


class Processor:
    latency = 0

    def __init__(self, fs: float):
        self.fs = float(fs)

    def process(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


# ---------------------------------------------------------------- static curves

def soft_clip(v):
    return np.tanh(4.0 * v) / math.tanh(4.0)


def asym_clip(v):
    return np.tanh(3.0 * (v + 0.2)) - math.tanh(0.6)


def hard_clip(v):
    return np.clip(2.0 * v, -0.7, 0.7)


# ---------------------------------------------------------------- linear


class B01Gain(Processor):
    def process(self, x):
        return -0.5 * x


class B02Delay(Processor):
    latency = 37

    def __init__(self, fs):
        super().__init__(fs)
        self.delay = dsp.Delay(37)

    def process(self, x):
        return self.delay(x)


class B03OnePole(Processor):
    def __init__(self, fs):
        super().__init__(fs)
        self.f = dsp.Filter(*dsp.one_pole_lowpass(2000.0, fs))

    def process(self, x):
        return self.f(x)


class B04Peak(Processor):
    def __init__(self, fs):
        super().__init__(fs)
        self.f = dsp.Filter(*dsp.peaking(1000.0, 9.0, 2.0, fs))

    def process(self, x):
        return self.f(x)


def b05_sections(fs):
    return [dsp.highpass2(80.0, 1 / math.sqrt(2), fs),
            dsp.peaking(3000.0, -4.0, 1.4, fs),
            dsp.high_shelf(8000.0, 3.0, fs)]


class B05CascadeEq(Processor):
    def __init__(self, fs):
        super().__init__(fs)
        self.f = dsp.Chain(*(dsp.Filter(b, a) for b, a in b05_sections(fs)))

    def process(self, x):
        return self.f(x)


# ---------------------------------------------------------------- nonlinear


class _Oversampled(Processor):
    curve = staticmethod(soft_clip)

    def __init__(self, fs):
        super().__init__(fs)
        self.os = dsp.Oversampler(self.curve, OVERSAMPLE, fs)
        self.latency = self.os.latency

    def process(self, x):
        return self.os(x)


class B06SoftClip(_Oversampled):
    curve = staticmethod(soft_clip)


class B07AsymClip(_Oversampled):
    curve = staticmethod(asym_clip)

    def __init__(self, fs):
        super().__init__(fs)
        self.dc = dsp.Filter(*dsp.one_pole_highpass(10.0, fs))

    def process(self, x):
        return self.dc(self.os(x))


class B08HardClip(_Oversampled):
    curve = staticmethod(hard_clip)


class B09WienerHammerstein(Processor):
    def __init__(self, fs):
        super().__init__(fs)
        self.pre = dsp.Filter(*dsp.one_pole_lowpass(4000.0, fs))
        self.os = dsp.Oversampler(soft_clip, OVERSAMPLE, fs)
        self.post = dsp.Filter(*dsp.peaking(800.0, 6.0, 1.0, fs))
        self.latency = self.os.latency

    def process(self, x):
        return self.post(self.os(self.pre(x)))


class B10Parallel(Processor):
    def __init__(self, fs):
        super().__init__(fs)
        self.a = dsp.Oversampler(soft_clip, OVERSAMPLE, fs)
        self.bp = dsp.Filter(*dsp.bandpass2(1000.0, 1.0, fs))
        self.b = dsp.Oversampler(hard_clip, OVERSAMPLE, fs)
        self.latency = self.a.latency

    def process(self, x):
        return 0.6 * self.a(x) + 0.4 * self.b(self.bp(x))


class B11StatefulSaturator(Processor):
    """tanh stage whose bias follows a 50 ms envelope of the input."""

    def __init__(self, fs):
        super().__init__(fs)
        coef = math.exp(-1.0 / (0.050 * fs))
        self.env = dsp.Filter([1 - coef], [1.0, -coef])
        self.os = dsp.Oversampler(self._curve, OVERSAMPLE, fs)
        self.latency = self.os.latency

    @staticmethod
    def _curve(v, bias):
        return (np.tanh(3.0 * (v + bias)) - np.tanh(3.0 * bias)) / math.tanh(3.0)

    def process(self, x):
        bias = 0.5 * self.env(np.abs(x))
        return self.os(x, bias)


class B12Compressor(Processor):
    """Feed-forward compressor with an RMS detector.

    Threshold -20 dBFS, ratio 4:1, attack 5 ms, release 120 ms, hard knee.
    """

    threshold_db = -20.0
    ratio = 4.0

    def __init__(self, fs):
        super().__init__(fs)
        self.att = math.exp(-1.0 / (0.005 * fs))
        self.rel = math.exp(-1.0 / (0.120 * fs))
        self.ms = 0.0

    def process(self, x):
        att, rel, ms = self.att, self.rel, self.ms
        p = (x * x).tolist()
        out = [0.0] * len(p)
        for i, pi in enumerate(p):
            c = att if pi > ms else rel
            ms = c * ms + (1.0 - c) * pi
            out[i] = ms
        self.ms = ms
        level_db = 10.0 * np.log10(np.asarray(out) + 1e-30)
        over = np.maximum(level_db - self.threshold_db, 0.0)
        gain = 10.0 ** (-over * (1.0 - 1.0 / self.ratio) / 20.0)
        return x * gain


def b13_sections(fs):
    return [dsp.allpass1(300.0, fs), dsp.allpass2(2000.0, 0.7, fs)]


class B13AllPass(Processor):
    """First-order all-pass at 300 Hz then second-order all-pass at 2 kHz
    (Q 0.7): flat magnitude, frequency-dependent delay, not minimum phase."""

    def __init__(self, fs):
        super().__init__(fs)
        self.f = dsp.Chain(*(dsp.Filter(b, a) for b, a in b13_sections(fs)))

    def process(self, x):
        return self.f(x)


class B14LookaheadLimiter(Processor):
    """Peak limiter with 64 samples of lookahead, which it reports as latency.

    Ceiling -6 dBFS, instant attack over the lookahead window, 50 ms
    exponential release. The output is the input delayed by 64 samples times
    the gain, so it never exceeds the ceiling.
    """

    lookahead = 64
    ceiling = 0.5

    def __init__(self, fs):
        super().__init__(fs)
        self.latency = self.lookahead
        self.rel = math.exp(-1.0 / (0.050 * fs))
        self.hist = np.zeros(self.lookahead)
        self.g = 1.0

    def process(self, x):
        n = len(x)
        buf = np.concatenate([self.hist, x])
        a = np.abs(buf)
        # Window peak over the delayed sample and the lookahead after it.
        win = np.lib.stride_tricks.sliding_window_view(a, self.lookahead + 1).max(axis=1)
        target = np.minimum(1.0, self.ceiling / np.maximum(win, 1e-12)).tolist()
        g, rel = self.g, self.rel
        gains = [0.0] * n
        for i, t in enumerate(target):
            g = t if t < g else rel * g + (1.0 - rel) * t
            gains[i] = g
        self.g = g
        y = buf[:n] * np.asarray(gains)
        self.hist = buf[n:]
        return y


# ---------------------------------------------------------------- negative controls


class B15BaseRateClip(Processor):
    """B08's hard clip run at the base rate, with no oversampling: every
    harmonic above fs / 2 folds back into the audio band."""

    def process(self, x):
        return hard_clip(np.asarray(x, np.float64))


class B16ShortFilterClip(Processor):
    """B06's soft clip at 2x through a short filter (8 taps per phase, 60 dB
    stop-band): some harmonics fold back, attenuated."""

    def __init__(self, fs):
        super().__init__(fs)
        self.os = dsp.Oversampler(soft_clip, 2, fs, taps_per_phase=8, attenuation_db=60.0)
        self.latency = self.os.latency

    def process(self, x):
        return self.os(x)


class B17ColouredCompressor(Processor):
    """B12's compressor between gentle input and output stages, as analog
    style compressors have: a one-pole high-pass at 8 Hz before it and a
    one-pole low-pass at 20 kHz after it. Even quiet signal is coloured."""

    def __init__(self, fs):
        super().__init__(fs)
        self.pre = dsp.Filter(*dsp.one_pole_highpass(8.0, fs))
        self.comp = B12Compressor(fs)
        self.out = dsp.Filter(*dsp.one_pole_lowpass(20000.0, fs))

    def process(self, x):
        return self.out(self.comp.process(self.pre(np.asarray(x, np.float64))))


class N01Noise(Processor):
    """Adds unseeded Gaussian noise at -40 dBFS RMS: stochastic by design."""

    def __init__(self, fs):
        super().__init__(fs)
        self.rng = np.random.default_rng()

    def process(self, x):
        return x + 0.01 * self.rng.standard_normal(len(x))


class N02ModDelay(Processor):
    """Delay modulated by a 0.5 Hz sine: time-varying by design."""

    base_ms, depth_ms, rate_hz = 5.0, 2.0, 0.5

    def __init__(self, fs):
        super().__init__(fs)
        self.hist = np.zeros(int(math.ceil((self.base_ms + self.depth_ms) * 1e-3 * fs)) + 2)
        self.n = 0

    def process(self, x):
        n = len(x)
        buf = np.concatenate([self.hist, x])
        t = (self.n + np.arange(n)) / self.fs
        d = (self.base_ms + self.depth_ms * np.sin(2 * math.pi * self.rate_hz * t)) * 1e-3 * self.fs
        pos = len(self.hist) + np.arange(n) - d
        i0 = np.floor(pos).astype(int)
        frac = pos - i0
        y = (1 - frac) * buf[i0] + frac * buf[i0 + 1]
        self.hist = buf[-len(self.hist):]
        self.n += n
        return y


PROCESSORS = {
    "B01": B01Gain, "B02": B02Delay, "B03": B03OnePole, "B04": B04Peak, "B05": B05CascadeEq,
    "B06": B06SoftClip, "B07": B07AsymClip, "B08": B08HardClip, "B09": B09WienerHammerstein,
    "B10": B10Parallel, "B11": B11StatefulSaturator, "B12": B12Compressor,
    "B13": B13AllPass, "B14": B14LookaheadLimiter, "B15": B15BaseRateClip, "B16": B16ShortFilterClip,
    "B17": B17ColouredCompressor,
    "N01": N01Noise, "N02": N02ModDelay,
}
