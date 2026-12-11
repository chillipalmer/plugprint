"""Streaming building blocks shared by the benchmark processors.

All state is carried between blocks, so a processor's output never depends on
the block size it is driven with.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal


# ---------------------------------------------------------------- filter design


def one_pole_lowpass(fc: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear one-pole low-pass, prewarped so the -3 dB point is at fc."""
    k = math.tan(math.pi * fc / fs)
    return np.array([k, k]) / (1 + k), np.array([1.0, (k - 1) / (k + 1)])


def one_pole_highpass(fc: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    k = math.tan(math.pi * fc / fs)
    return np.array([1.0, -1.0]) / (1 + k), np.array([1.0, (k - 1) / (k + 1)])


def _norm(b, a):
    b, a = np.asarray(b, float), np.asarray(a, float)
    return b / a[0], a / a[0]


def peaking(f0: float, gain_db: float, q: float, fs: float):
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2 * q)
    c = math.cos(w0)
    return _norm([1 + alpha * a_, -2 * c, 1 - alpha * a_], [1 + alpha / a_, -2 * c, 1 - alpha / a_])


def highpass2(f0: float, q: float, fs: float):
    w0 = 2 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2 * q)
    c = math.cos(w0)
    return _norm([(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + alpha, -2 * c, 1 - alpha])


def bandpass2(f0: float, q: float, fs: float):
    """Constant 0 dB peak gain band-pass."""
    w0 = 2 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2 * q)
    c = math.cos(w0)
    return _norm([alpha, 0.0, -alpha], [1 + alpha, -2 * c, 1 - alpha])


def high_shelf(f0: float, gain_db: float, fs: float, slope: float = 1.0):
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / fs
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / 2 * math.sqrt((a_ + 1 / a_) * (1 / slope - 1) + 2)
    sa = 2 * math.sqrt(a_) * alpha
    b = [a_ * ((a_ + 1) + (a_ - 1) * c + sa), -2 * a_ * ((a_ - 1) + (a_ + 1) * c), a_ * ((a_ + 1) + (a_ - 1) * c - sa)]
    a = [(a_ + 1) - (a_ - 1) * c + sa, 2 * ((a_ - 1) - (a_ + 1) * c), (a_ + 1) - (a_ - 1) * c - sa]
    return _norm(b, a)


def allpass2(f0: float, q: float, fs: float):
    w0 = 2 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2 * q)
    c = math.cos(w0)
    return _norm([1 - alpha, -2 * c, 1 + alpha], [1 + alpha, -2 * c, 1 - alpha])


def allpass1(fc: float, fs: float):
    k = math.tan(math.pi * fc / fs)
    a1 = (k - 1) / (k + 1)
    return np.array([a1, 1.0]), np.array([1.0, a1])


# ---------------------------------------------------------------- streaming parts


class Filter:
    """IIR or FIR section with state carried across blocks."""

    def __init__(self, b, a=(1.0,)):
        self.b = np.asarray(b, float)
        self.a = np.asarray(a, float)
        self.zi = np.zeros(max(len(self.a), len(self.b)) - 1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.zi.size == 0:
            return self.b[0] * x
        y, self.zi = signal.lfilter(self.b, self.a, x, zi=self.zi)
        return y


class Chain:
    def __init__(self, *stages):
        self.stages = stages

    def __call__(self, x):
        for s in self.stages:
            x = s(x)
        return x


class Delay:
    def __init__(self, samples: int):
        self.buf = np.zeros(samples)

    def __call__(self, x):
        if self.buf.size == 0:
            return x
        joined = np.concatenate([self.buf, x])
        self.buf = joined[len(x):]
        return joined[: len(x)]


def oversampling_filter(factor: int, fs: float, taps_per_phase: int = 56,
                        passband_hz: float = 20_000.0, attenuation_db: float = 140.0) -> np.ndarray:
    """Linear-phase Kaiser low-pass at factor * fs.

    Length is factor * taps_per_phase + 1 so the up/down pair delays the signal
    by exactly taps_per_phase base-rate samples.
    """
    n = factor * taps_per_phase + 1
    fs_hi = factor * fs
    stop = fs - min(passband_hz, 0.4167 * fs)  # first image of the passband edge
    edge = min(passband_hz, 0.4167 * fs)
    cutoff = (edge + stop) / 2
    beta = signal.kaiser_beta(attenuation_db)
    h = signal.firwin(n, cutoff, window=("kaiser", beta), fs=fs_hi)
    return h / h.sum()


class Oversampler:
    """Streaming polyphase up/down sampler around a memoryless function.

    Total delay is exactly `latency` base-rate samples.
    """

    def __init__(self, fn, factor: int, fs: float, taps_per_phase: int = 56, attenuation_db: float = 140.0):
        self.fn = fn
        self.m = factor
        h = oversampling_filter(factor, fs, taps_per_phase, attenuation_db=attenuation_db)
        self.latency = (len(h) - 1) // factor
        padded = np.concatenate([h, np.zeros((-len(h)) % factor)])
        self.phases = [padded[p::factor] for p in range(factor)]
        self.up_zi = [np.zeros(len(ph) - 1) for ph in self.phases]
        self.down_zi = [np.zeros(len(ph) - 1) for ph in self.phases]
        self.prev_row = np.zeros(factor)

    def upsample(self, x: np.ndarray) -> np.ndarray:
        out = np.empty((len(x), self.m))
        for p, ph in enumerate(self.phases):
            out[:, p], self.up_zi[p] = signal.lfilter(ph * self.m, 1.0, x, zi=self.up_zi[p])
        return out.reshape(-1)

    def downsample(self, v: np.ndarray) -> np.ndarray:
        rows = v.reshape(-1, self.m)
        y = np.zeros(rows.shape[0])
        for p, ph in enumerate(self.phases):
            if p == 0:
                col = rows[:, 0]
            else:
                col = np.concatenate([[self.prev_row[self.m - p]], rows[:-1, self.m - p]])
            yp, self.down_zi[p] = signal.lfilter(ph, 1.0, col, zi=self.down_zi[p])
            y += yp
        self.prev_row = rows[-1].copy()
        return y

    def __call__(self, x: np.ndarray, *aux: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        held = [np.repeat(a, self.m) for a in aux]
        return self.downsample(self.fn(self.upsample(x), *held))
