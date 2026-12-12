"""Level-dependent curve for stateful targets such as compressors and
saturators whose bias or gain follows the signal level.

A peak or RMS detector with separate attack and release smoothing measures
the input level in dB. A gain surface, a two-dimensional cubic spline of
(input, level), multiplies the input, and a level-only spline adds to it;
both are evaluated inside the oversampler:

    e[n] = c * e[n-1] + (1 - c) * |x[n]|^p,  c = attack if |x|^p > e else release
    L[n] = (10 / p) * 10 * log10(e[n])  (dB, clipped to the fitted range)
    F(u, L) = u * S(u, L) + D(L)
    y    = down( F(up(x), hold(L delayed by d)) )

Everything is plain arrays, played back in float64.
"""
from __future__ import annotations

import math

import numpy as np

from . import dsp
from .base import Model

LEVEL_FLOOR_DB = -120.0


def smoothing(tau_s: float, fs: float) -> float:
    return math.exp(-1.0 / (tau_s * fs)) if tau_s > 0 else 0.0


def detector(x: np.ndarray, power: int, att: float, rel: float, state: float = 0.0) -> tuple[np.ndarray, float]:
    """Attack/release smoothing of |x|^power; returns (envelope, last state)."""
    p = (np.abs(x) ** power).tolist()
    out = [0.0] * len(p)
    e = state
    for i, v in enumerate(p):
        c = att if v > e else rel
        e = c * e + (1.0 - c) * v
        out[i] = e
    return np.asarray(out), e


def level_db(env: np.ndarray, power: int) -> np.ndarray:
    return (20.0 / power) * np.log10(np.maximum(env, 10 ** (LEVEL_FLOOR_DB * power / 20.0)))


def level_knots(n_coef: int, lo: float, hi: float, unit: np.ndarray | None = None) -> np.ndarray:
    """Clamped cubic knots on [lo, hi] dB; `unit` gives inner knots on [0, 1]
    (uniform when absent)."""
    u = np.linspace(0.0, 1.0, n_coef - 2) if unit is None else np.asarray(unit, np.float64)
    inner = lo + (hi - lo) * u
    inner[0], inner[-1] = lo, hi
    return np.concatenate([[lo] * 3, inner, [hi] * 3])


def check_level_unit(unit: np.ndarray, n_coef: int) -> None:
    if unit.shape != (n_coef - 2,) or unit[0] != 0.0 or unit[-1] != 1.0 or np.any(np.diff(unit) <= 0):
        raise ValueError("level knots must rise strictly from 0 to 1, one fewer than coefs - 1")


def design(u: np.ndarray, lvl: np.ndarray, kx: int, ke: int, r: float, lo: float, hi: float,
           level_unit: np.ndarray | None = None):
    """Sparse design matrices of the input and level bases (clipped)."""
    from scipy.interpolate import BSpline
    bx = BSpline.design_matrix(np.clip(u, -r, r), dsp.knots(kx, r), 3)
    be = BSpline.design_matrix(np.clip(lvl, lo, hi), level_knots(ke, lo, hi, level_unit), 3)
    return bx, be


def tensor_columns(bx, be, u):
    """Design matrix of the surface F(u, L) = u * S(u, L) + D(L): the gain
    part is the row-wise Kronecker product of the bases scaled by u, then the
    level-only part. Shape (n, (kx + 1) * ke); the last ke columns are D.
    Writing F as u times a gain keeps quiet signals as accurate, relative to
    their size, as loud ones."""
    from scipy import sparse
    bx, be = bx.tocsr(), be.tocsr()
    n, kx, ke = bx.shape[0], bx.shape[1], be.shape[1]
    ix, vx = bx.indices.reshape(n, 4), bx.data.reshape(n, 4)
    ie, ve = be.indices.reshape(n, 4), be.data.reshape(n, 4)
    cols = np.concatenate([(ix[:, :, None] * ke + ie[:, None, :]).reshape(n, 16), kx * ke + ie], axis=1)
    vals = np.concatenate([(vx[:, :, None] * ve[:, None, :]).reshape(n, 16) * np.asarray(u)[:, None], ve], axis=1)
    indptr = np.arange(0, 20 * n + 1, 20)
    return sparse.csr_matrix((vals.ravel(), cols.ravel(), indptr), shape=(n, (kx + 1) * ke))


def surface(u, lvl, coef, r, lo, hi, level_unit=None):
    """coef has shape (kx + 1, ke): gain coefficients, then the level-only row."""
    kx, ke = coef.shape[0] - 1, coef.shape[1]
    bx, be = design(u, lvl, kx, ke, r, lo, hi, level_unit)
    return u * np.asarray((bx @ coef[:kx]) * be.toarray()).sum(axis=1) + be @ coef[kx]


def fir_block(h: np.ndarray, x: np.ndarray, hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stream x through the FIR h (FFT convolution, for long filters); hist
    holds the last len(h) - 1 inputs and is returned updated."""
    from scipy.signal import oaconvolve
    buf = np.concatenate([hist, x])
    k = len(hist)
    y = oaconvolve(buf, h)[k:k + len(x)]
    return y, buf[len(buf) - k:] if k else hist


class DynamicCurveModel(Model):
    family = "dynamic_curve"

    def __init__(self, sample_rate: int, *, power: int, attack_s: float, release_s: float, delay: int,
                 r: float, level_lo: float, level_hi: float, coef: np.ndarray, oversampling: int,
                 level_unit: np.ndarray | None = None, os_filter: dict | None = None,
                 post: np.ndarray | None = None, pre: np.ndarray | None = None):
        super().__init__(sample_rate)
        #: fixed input and output filters (lab.fit.post) around the detector and surface
        self.pre = None if pre is None else np.asarray(pre, np.float64)
        self.post = None if post is None else np.asarray(post, np.float64)
        self.power = int(power)
        self.attack_s, self.release_s = float(attack_s), float(release_s)
        self.att = smoothing(self.attack_s, sample_rate)
        self.rel = smoothing(self.release_s, sample_rate)
        self.delay = int(delay)
        self.r, self.level_lo, self.level_hi = float(r), float(level_lo), float(level_hi)
        self.coef = np.asarray(coef, np.float64)
        self.level_unit = None if level_unit is None else np.asarray(level_unit, np.float64)
        if self.level_unit is not None:
            check_level_unit(self.level_unit, self.coef.shape[1])
        self.oversampling = int(oversampling)
        self.os_filter = None if os_filter is None else dict(os_filter)
        spec = dsp.make_spec(sample_rate, self.oversampling, self.os_filter)
        self.spec = None if isinstance(spec, dsp.IdentitySpec) else spec
        self.latency = self.spec.latency if self.spec else 0
        self.reset()

    def reset(self):
        self._post_zi = None if self.post is None else np.zeros(len(self.post) - 1)
        self._pre_zi = None if self.pre is None else np.zeros(len(self.pre) - 1)
        self._env = 0.0
        self._lvl_hist = np.full(self.delay, LEVEL_FLOOR_DB)
        self._held = None
        if self.spec:
            self._os = dsp.make_stream(self.spec, self._fn)

    def _fn(self, U):
        return surface(U, self._held, self.coef, self.r, self.level_lo, self.level_hi, self.level_unit)

    def levels(self, x):
        env, self._env = detector(x, self.power, self.att, self.rel, self._env)
        lvl = level_db(env, self.power)
        if self.delay:
            buf = np.concatenate([self._lvl_hist, lvl])
            lvl, self._lvl_hist = buf[:len(x)], buf[len(x):]
        return lvl

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        if len(x) == 0:
            return x
        if self.pre is not None:
            x, self._pre_zi = fir_block(self.pre, x, self._pre_zi)
        lvl = self.levels(x)
        if not self.spec:
            y = surface(x, lvl, self.coef, self.r, self.level_lo, self.level_hi, self.level_unit)
        else:
            self._held = np.repeat(lvl, self.oversampling)
            y = self._os(x)
        if self.post is None:
            return y
        y, self._post_zi = fir_block(self.post, y, self._post_zi)
        return y

    def with_filters(self, pre: np.ndarray | None, post: np.ndarray | None) -> "DynamicCurveModel":
        """The same model with other fixed input and output filters (or none)."""
        new = self.variant(self.oversampling, self.os_filter)
        new.delay = self.delay
        new.pre = None if pre is None else np.asarray(pre, np.float64)
        new.post = None if post is None else np.asarray(post, np.float64)
        new.reset()
        return new

    def config(self):
        kx, ke = self.coef.shape[0] - 1, self.coef.shape[1]
        return {"power": self.power, "attack_s": self.attack_s, "release_s": self.release_s,
                "delay": self.delay, "r": self.r, "level_lo": self.level_lo, "level_hi": self.level_hi,
                "input_coefs": kx, "level_coefs": ke, "oversampling": self.oversampling,
                "adapted_level_knots": self.level_unit is not None,
                "post_taps": 0 if self.post is None else len(self.post),
                "pre_taps": 0 if self.pre is None else len(self.pre),
                **({"os_filter": self.os_filter} if self.os_filter else {})}

    def variant(self, oversampling: int, os_filter: dict | None) -> "DynamicCurveModel":
        """The same detector and surface played through another oversampler.
        The level delay lines the held level up with the oversampled input,
        so it scales with the oversampler's latency."""
        new = dsp.make_spec(self.sample_rate, oversampling, os_filter)
        delay = round(self.delay * new.latency / self.latency) if self.latency else 0
        return DynamicCurveModel(self.sample_rate, power=self.power, attack_s=self.attack_s,
                                 release_s=self.release_s, delay=delay, r=self.r, level_lo=self.level_lo,
                                 level_hi=self.level_hi, coef=self.coef, oversampling=oversampling,
                                 level_unit=self.level_unit, os_filter=os_filter, post=self.post,
                                 pre=self.pre)

    def tensors(self):
        out = {"coef": self.coef}
        if self.level_unit is not None:
            out["level_knots"] = self.level_unit
        if self.post is not None:
            out["post"] = self.post
        if self.pre is not None:
            out["pre"] = self.pre
        return out

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        coef = tensors["coef"]
        if coef.shape != (config["input_coefs"] + 1, config["level_coefs"]):
            raise ValueError("dynamic curve coefficient shape does not match the manifest")
        if config["power"] not in (1, 2) or not 0 <= config["delay"] <= 4096:
            raise ValueError("dynamic curve detector settings are out of range")
        return cls(sample_rate, power=config["power"], attack_s=config["attack_s"],
                   release_s=config["release_s"], delay=config["delay"], r=config["r"],
                   level_lo=config["level_lo"], level_hi=config["level_hi"], coef=coef,
                   oversampling=config["oversampling"],
                   level_unit=tensors["level_knots"] if config.get("adapted_level_knots") else None,
                   os_filter=config.get("os_filter"),
                   post=tensors["post"] if config.get("post_taps") else None,
                   pre=tensors["pre"] if config.get("pre_taps") else None)
