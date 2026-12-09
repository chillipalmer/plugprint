"""Model-side signal processing: streaming FIR, the 4x oversampler and splines.

Every streaming part has an offline twin with an explicit adjoint, used by the
gradient-based fits. Offline and streaming paths compute the same function.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

OVERSAMPLE = 4


# ---------------------------------------------------------------- FIR


class StreamFIR:
    """Causal FIR filter with history kept across blocks (FFT based for long filters)."""

    def __init__(self, h: np.ndarray):
        self.h = np.asarray(h, np.float64)
        self.hist = np.zeros(len(self.h) - 1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(self.h) == 1:
            return self.h[0] * x
        buf = np.concatenate([self.hist, x])
        if len(self.h) <= 64:
            y = signal.lfilter(self.h, 1.0, buf)[len(self.hist):]
        else:
            y = signal.fftconvolve(buf, self.h, mode="valid")
        self.hist = buf[len(buf) - len(self.hist):]
        return y


def fir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Offline causal FIR, same length as x."""
    return signal.oaconvolve(x, h)[: len(x)]


def fir_adjoint(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Adjoint of fir(., h) applied to g."""
    return signal.oaconvolve(g, h[::-1])[len(h) - 1: len(h) - 1 + len(g)]


def fir_grad(g: np.ndarray, x: np.ndarray, taps: int) -> np.ndarray:
    """Gradient of <g, fir(x, h)> with respect to the taps of h."""
    full = signal.oaconvolve(g, x[::-1])
    return full[len(x) - 1: len(x) - 1 + taps]


# ---------------------------------------------------------------- oversampling


def halfband(fs_low: float, passband_hz: float = 20_000.0, stop_db: float = 120.0) -> np.ndarray:
    """Linear-phase Kaiser half-band low-pass for a 2x stage at 2 * fs_low.

    The transition band is symmetric about fs_low / 2, so passband_hz maps to a
    stop-band edge at fs_low - passband_hz.
    """
    fs_hi = 2 * fs_low
    width = (fs_low - 2 * passband_hz) / (fs_hi / 2)
    n, beta = signal.kaiserord(stop_db, width)
    n += (n + 1) % 2          # odd length
    h = signal.firwin(n, fs_low / 2, window=("kaiser", beta), fs=fs_hi)
    return h / h.sum()


class OversamplerSpec:
    """Two half-band 2x stages; total delay is an exact integer of base samples."""

    def __init__(self, fs: float, passband_hz: float = 20_000.0, stop_db: float = 120.0):
        self.h1 = halfband(fs, passband_hz, stop_db)
        h2 = halfband(2 * fs, passband_hz, stop_db)
        # A leading zero at 4x adds a quarter-sample delay; pad until the pair's
        # delay is a whole number of base samples.
        while ((len(self.h1) - 1) * 2 + (len(h2) - 1)) % 4:
            h2 = np.concatenate([[0.0], h2])
        self.h2 = h2
        self.latency = ((len(self.h1) - 1) * 2 + (len(self.h2) - 1)) // 4


def up2(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    z = np.zeros(2 * len(x))
    z[::2] = 2.0 * x
    return fir(z, h)


def up2_adjoint(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    return 2.0 * fir_adjoint(g, h)[::2]


def down2(v: np.ndarray, h: np.ndarray) -> np.ndarray:
    return fir(v, h)[::2]


def down2_adjoint(g: np.ndarray, h: np.ndarray, n: int) -> np.ndarray:
    z = np.zeros(n)
    z[::2] = g
    return fir_adjoint(z, h)


def up4(x, spec: OversamplerSpec):
    return up2(up2(x, spec.h1), spec.h2)


def up4_adjoint(g, spec: OversamplerSpec):
    return up2_adjoint(up2_adjoint(g, spec.h2), spec.h1)


def down4(v, spec: OversamplerSpec):
    return down2(down2(v, spec.h2), spec.h1)


def down4_adjoint(g, spec: OversamplerSpec, n4: int):
    return down2_adjoint(down2_adjoint(g, spec.h1, n4 // 2), spec.h2, n4)


class StreamUp2:
    def __init__(self, h):
        self.f = StreamFIR(h)

    def __call__(self, x):
        z = np.zeros(2 * len(x))
        z[::2] = 2.0 * x
        return self.f(z)


class StreamDown2:
    def __init__(self, h):
        self.f = StreamFIR(h)

    def __call__(self, v):
        return self.f(v)[::2]


class StreamOversampler:
    """Streaming 4x up, function, 4x down."""

    def __init__(self, spec: OversamplerSpec, fn):
        self.u1, self.u2 = StreamUp2(spec.h1), StreamUp2(spec.h2)
        self.d2, self.d1 = StreamDown2(spec.h2), StreamDown2(spec.h1)
        self.fn = fn

    def __call__(self, x):
        return self.d1(self.d2(self.fn(self.u2(self.u1(x)))))


# ---------------------------------------------------------------- spline


class CubicCurve:
    """Static curve: cubic B-spline on [-r, r], linear beyond, with fixed knots."""

    def __init__(self, coef: np.ndarray, r: float):
        self.coef = np.asarray(coef, np.float64)
        self.r = float(r)
        self.t = knots(len(self.coef), self.r)
        from scipy.interpolate import BSpline
        self._s = BSpline(self.t, self.coef, 3, extrapolate=False)
        self._d = self._s.derivative()
        self.edge = (float(self._s(-self.r)), float(self._s(self.r)))
        self.slope = (float(self._d(-self.r)), float(self._d(self.r)))

    def __call__(self, u: np.ndarray) -> np.ndarray:
        c = np.clip(u, -self.r, self.r)
        y = self._s(c)
        lo, hi = u < -self.r, u > self.r
        y[lo] = self.edge[0] + self.slope[0] * (u[lo] + self.r)
        y[hi] = self.edge[1] + self.slope[1] * (u[hi] - self.r)
        return y

    def derivative(self, u: np.ndarray) -> np.ndarray:
        c = np.clip(u, -self.r, self.r)
        d = self._d(c)
        d[u < -self.r] = self.slope[0]
        d[u > self.r] = self.slope[1]
        return d


KNOT_WARP = 3.0


def knots(n_coef: int, r: float) -> np.ndarray:
    """Clamped cubic knots on [-r, r], denser near zero (sinh warp) so small
    signals still span several spline pieces."""
    t = np.linspace(-1.0, 1.0, n_coef - 2)
    inner = r * np.sinh(KNOT_WARP * t) / np.sinh(KNOT_WARP)
    inner[0], inner[-1] = -r, r
    return np.concatenate([[-r] * 3, inner, [r] * 3])


def basis(u: np.ndarray, n_coef: int, r: float):
    """Sparse design matrix of the cubic B-spline basis at clipped u."""
    from scipy.interpolate import BSpline
    return BSpline.design_matrix(np.clip(u, -r, r), knots(n_coef, r), 3)
