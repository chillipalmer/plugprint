"""Model-side signal processing: streaming FIR, the 4x oversampler and splines.

Every streaming part has an offline twin with an explicit adjoint, used by the
gradient-based fits. Offline and streaming paths compute the same function.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

OVERSAMPLE = 16
BASE_STOP_DB = 150.0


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


def halfband(fs_low: float, passband_hz: float = 20_000.0, stop_db: float = 120.0,
             stop_hz: float | None = None) -> np.ndarray:
    """Linear-phase Kaiser low-pass for a 2x stage at 2 * fs_low.

    By default the transition band is symmetric about fs_low / 2 (a half-band
    filter), so passband_hz maps to a stop-band edge at fs_low - passband_hz.
    Pass stop_hz to place the stop-band edge elsewhere.
    """
    fs_hi = 2 * fs_low
    stop = fs_low - passband_hz if stop_hz is None else stop_hz
    width = (stop - passband_hz) / (fs_hi / 2)
    n, beta = signal.kaiserord(stop_db, width)
    n += (n + 1) % 2          # odd length
    h = signal.firwin(n, (passband_hz + stop) / 2, window=("kaiser", beta), fs=fs_hi)
    return h / h.sum()


class OversamplerSpec:
    """Cascade of half-band 2x stages (factor 2, 4, 8 or 16); the up/down pair
    delays the signal by an exact integer number of base samples."""

    def __init__(self, fs: float, factor: int = OVERSAMPLE, passband_hz: float = 20_000.0,
                 stop_db: float = 120.0):
        stages = int(round(math.log2(factor)))
        if 2 ** stages != factor or stages < 1:
            raise ValueError("oversampling factor must be a power of two")
        self.factor = factor
        # The base-rate stage gets a deeper stop-band: curve harmonics just
        # above fs / 2 fold back into the audio band through its transition
        # band, and the targets we compare against use about 140 dB there.
        self.stages = [halfband(fs * 2 ** s, passband_hz, BASE_STOP_DB if s == 0 else stop_db)
                       for s in range(stages)]
        # Round-trip delay in samples at the highest rate: each symmetric stage
        # filter delays by (L - 1) / 2 at its own rate, once going up and once
        # coming down. Leading zeros on the last stage add one top-rate sample
        # each way, so two per zero; pad until the delay is whole base samples.
        base = sum((len(h) - 1) * 2 ** (stages - s - 1) for s, h in enumerate(self.stages))
        pad = 0
        while (base + 2 * pad) % factor:
            pad += 1
        if pad:
            self.stages[-1] = np.concatenate([np.zeros(pad), self.stages[-1]])
        self.latency = (base + 2 * pad) // factor

    # Two-stage names kept for readability in the 4x case.
    @property
    def h1(self):
        return self.stages[0]

    @property
    def h2(self):
        return self.stages[1]


# Offline 2x stages run polyphase (scipy upfirdn), so the zero-stuffed or
# discarded samples cost nothing. Outputs match a causal FIR on the full-rate
# signal exactly.


def up2(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return signal.upfirdn(2.0 * h, x, up=2)[: 2 * len(x)]


def up2_adjoint(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(g)
    r = np.concatenate([[0.0], g[::-1]])
    return 2.0 * signal.upfirdn(h, r, down=2)[1: n // 2 + 1][::-1].copy()


def down2(v: np.ndarray, h: np.ndarray) -> np.ndarray:
    return signal.upfirdn(h, v, down=2)[: (len(v) + 1) // 2]


def down2_adjoint(g: np.ndarray, h: np.ndarray, n: int) -> np.ndarray:
    u = signal.upfirdn(h, g[::-1], up=2)
    if n % 2 == 0:
        u = np.concatenate([[0.0], u])
    return u[:n][::-1].copy()


def up(x, spec: OversamplerSpec):
    for h in spec.stages:
        x = up2(x, h)
    return x


def up_adjoint(g, spec: OversamplerSpec):
    for h in reversed(spec.stages):
        g = up2_adjoint(g, h)
    return g


def down(v, spec: OversamplerSpec):
    for h in reversed(spec.stages):
        v = down2(v, h)
    return v


def down_adjoint(g, spec: OversamplerSpec, n_hi: int):
    sizes = [n_hi // 2 ** k for k in range(len(spec.stages))][::-1]   # lengths before each down2, lowest first
    for h, n in zip(spec.stages, sizes):
        g = down2_adjoint(g, h, n)
    return g


# 4x names used by earlier code and tests
up4, up4_adjoint, down4, down4_adjoint = up, up_adjoint, down, down_adjoint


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
    """Streaming up, function, down."""

    def __init__(self, spec: OversamplerSpec, fn):
        self.ups = [StreamUp2(h) for h in spec.stages]
        self.downs = [StreamDown2(h) for h in reversed(spec.stages)]
        self.fn = fn

    def __call__(self, x):
        for u in self.ups:
            x = u(x)
        x = self.fn(x)
        for d in self.downs:
            x = d(x)
        return x


# ---------------------------------------------------------------- spline


class CubicCurve:
    """Static curve: cubic B-spline on [-r, r], linear beyond. Knots are the
    default sinh-warped set unless `unit` (inner knots on [-1, 1]) is given."""

    def __init__(self, coef: np.ndarray, r: float, unit: np.ndarray | None = None):
        self.coef = np.asarray(coef, np.float64)
        self.r = float(r)
        self.unit = None if unit is None else np.asarray(unit, np.float64)
        self.t = knots(len(self.coef), self.r, self.unit)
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

    def second_derivative(self, u: np.ndarray) -> np.ndarray:
        return self._s.derivative(2)(np.clip(u, -self.r, self.r))


KNOT_WARP = 3.0
#: share of the knots that follow the curve's curvature when knots adapt
KNOT_ADAPT_SHARE = 0.5


def warped_unit_knots(n_coef: int) -> np.ndarray:
    """Default inner knots on [-1, 1], denser near zero (sinh warp) so small
    signals still span several spline pieces."""
    t = np.linspace(-1.0, 1.0, n_coef - 2)
    unit = np.sinh(KNOT_WARP * t) / np.sinh(KNOT_WARP)
    unit[0], unit[-1] = -1.0, 1.0
    return unit


def check_unit_knots(unit: np.ndarray, n_coef: int) -> None:
    if unit.shape != (n_coef - 2,) or unit[0] != -1.0 or unit[-1] != 1.0 or np.any(np.diff(unit) <= 0):
        raise ValueError("spline knots must rise strictly from -1 to 1, one fewer than coefs - 1")


def knots(n_coef: int, r: float, unit: np.ndarray | None = None) -> np.ndarray:
    """Clamped cubic knots on [-r, r]."""
    inner = r * (warped_unit_knots(n_coef) if unit is None else np.asarray(unit, np.float64))
    inner[0], inner[-1] = -r, r
    return np.concatenate([[-r] * 3, inner, [r] * 3])


def adapt_unit_knots(curve: CubicCurve, share: float = KNOT_ADAPT_SHARE, grid: int = 8001,
                     min_gap: float = 1e-4) -> np.ndarray:
    """Move knots towards where the curve bends: mix the default warped
    distribution with one whose density follows sqrt(|f''|), so kinks and
    knees get short spline pieces and ringing away from them dies out."""
    n = len(curve.coef)
    base = warped_unit_knots(n)
    w = np.linspace(-1.0, 1.0, grid)
    cdf_base = np.interp(w, base, np.linspace(0.0, 1.0, n - 2))
    dens = np.sqrt(np.abs(curve.second_derivative(w * curve.r)))
    cdf_curv = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(w))])
    if not np.isfinite(cdf_curv[-1]) or cdf_curv[-1] <= 0:
        return base
    cdf = (1 - share) * cdf_base + share * cdf_curv / cdf_curv[-1]
    unit = np.interp(np.linspace(0.0, 1.0, n - 2), cdf, w)
    for i in range(1, n - 2):           # keep pieces from collapsing
        unit[i] = max(unit[i], unit[i - 1] + min_gap)
    unit = np.minimum(unit, 1.0 - min_gap * np.arange(n - 3, -1, -1))
    unit[0], unit[-1] = -1.0, 1.0
    return unit


CORNER_GAP = 1e-4


def corner_unit_knots(unit: np.ndarray, corners, gap: float = CORNER_GAP) -> np.ndarray | None:
    """Gather three knots at each corner position (on [-1, 1]), taking the
    knots nearest to it, so the cubic can turn a sharp corner there (a hard
    clipper's knee) without rounding it or ringing either side. None when
    the corners do not fit."""
    unit = np.asarray(unit, np.float64).copy()
    inner = list(unit[1:-1])
    for w in corners:
        if not -1.0 + 4 * gap < w < 1.0 - 4 * gap or len(inner) < 3:
            return None
        for _ in range(3):
            inner.pop(int(np.argmin([abs(v - w) for v in inner])))
        inner += [w - gap, w, w + gap]
    out = np.concatenate([[-1.0], np.sort(inner), [1.0]])
    if len(out) != len(unit) or np.any(np.diff(out) <= 0):
        return None
    return out


def find_corners(curve: "CubicCurve", count: int = 2, grid: int = 8001) -> list[float]:
    """Unit positions where the curve bends most sharply (peaks of |f''|)."""
    from scipy.signal import find_peaks
    w = np.linspace(-1.0, 1.0, grid)
    g = np.abs(curve.second_derivative(w * curve.r))
    if not np.all(np.isfinite(g)) or g.max() <= 0:
        return []
    peaks, props = find_peaks(g, prominence=0.25 * g.max())
    order = np.argsort(props["prominences"])[::-1][:count]
    return sorted(float(w[peaks[i]]) for i in order)


def basis(u: np.ndarray, n_coef: int, r: float, unit: np.ndarray | None = None):
    """Sparse design matrix of the cubic B-spline basis at clipped u."""
    from scipy.interpolate import BSpline
    return BSpline.design_matrix(np.clip(u, -r, r), knots(n_coef, r, unit), 3)
