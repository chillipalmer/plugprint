"""Bias-shifted curve for stateful targets whose operating point moves with
the signal level, such as a saturating stage whose bias follows an envelope.

The same attack/release detector as the level-dependent curve measures the
input's envelope, here as a linear amplitude. One static curve f shapes the
input plus a level-dependent offset B, and a level-only term D adds to it;
everything runs inside the oversampler:

    e[n] = c * e[n-1] + (1 - c) * |x[n]|^p,  c = attack if |x|^p > e else release
    z[n] = e[n] ^ (1 / p)                    (clipped to the fitted range)
    y    = down( f(up(x) + B(z)) + D(z) )    (z held, delayed by d)

f is a cubic spline, linear beyond its range; B and D are cubic splines of z,
linear beyond the top of theirs. Far fewer unknowns than a full (input, level)
surface, so the curve's shape at loud levels is pinned by all the data.
"""
from __future__ import annotations

import numpy as np

from . import dsp
from .base import Model
from .dynamic import detector, level_knots, smoothing


def envelope(x: np.ndarray, power: int, att: float, rel: float, state: float = 0.0):
    env, state = detector(x, power, att, rel, state)
    return np.maximum(env, 0.0) ** (1.0 / power), state


def level_basis(z: np.ndarray, n_coef: int, lo: float, hi: float):
    """Sparse design matrix of the level splines: cubic on [lo, hi], linear
    beyond hi (with the end slope), constant below lo."""
    from scipy import sparse
    from scipy.interpolate import BSpline
    t = level_knots(n_coef, lo, hi)
    z = np.asarray(z, np.float64)
    B = BSpline.design_matrix(np.clip(z, lo, hi), t, 3).tocsr()
    over = z > hi
    if not over.any():
        return B
    eps = 1e-6 * (hi - lo)
    ends = BSpline.design_matrix(np.array([hi - eps, hi]), t, 3).toarray()
    slope = (ends[1] - ends[0]) / eps
    rows = np.flatnonzero(over)
    ext = sparse.csr_matrix((np.outer(z[rows] - hi, slope).ravel(),
                             (np.repeat(rows, n_coef), np.tile(np.arange(n_coef), len(rows)))),
                            shape=B.shape)
    return (B + ext).tocsr()


class BiasCurveModel(Model):
    family = "bias_curve"

    def __init__(self, sample_rate: int, *, power: int, attack_s: float, release_s: float, delay: int,
                 r: float, curve: np.ndarray, level_lo: float, level_hi: float, bias: np.ndarray,
                 offset: np.ndarray, oversampling: int):
        super().__init__(sample_rate)
        self.power = int(power)
        self.attack_s, self.release_s = float(attack_s), float(release_s)
        self.att = smoothing(self.attack_s, sample_rate)
        self.rel = smoothing(self.release_s, sample_rate)
        self.delay = int(delay)
        self.r = float(r)
        self.curve = np.asarray(curve, np.float64)
        self.level_lo, self.level_hi = float(level_lo), float(level_hi)
        self.bias = np.asarray(bias, np.float64)
        self.offset = np.asarray(offset, np.float64)
        if self.bias.shape != self.offset.shape or len(self.bias) < 4:
            raise ValueError("bias and offset splines need the same number (at least 4) of coefficients")
        self.oversampling = int(oversampling)
        self.spec = dsp.OversamplerSpec(sample_rate, self.oversampling)
        self.latency = self.spec.latency
        self._f = dsp.CubicCurve(self.curve, self.r)
        self.reset()

    def reset(self):
        self._env = 0.0
        self._hist = np.zeros(self.delay)
        self._held = None
        self._os = dsp.StreamOversampler(self.spec, self._fn)

    def shape(self, u: np.ndarray, z: np.ndarray) -> np.ndarray:
        bz = level_basis(z, len(self.bias), self.level_lo, self.level_hi)
        return self._f(u + bz @ self.bias) + bz @ self.offset

    def _fn(self, U):
        return self.shape(U, self._held)

    def levels(self, x):
        z, self._env = envelope(x, self.power, self.att, self.rel, self._env)
        if self.delay:
            buf = np.concatenate([self._hist, z])
            z, self._hist = buf[:len(x)], buf[len(x):]
        return z

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        if len(x) == 0:
            return x
        self._held = np.repeat(self.levels(x), self.oversampling)
        return self._os(x)

    def config(self):
        return {"power": self.power, "attack_s": self.attack_s, "release_s": self.release_s,
                "delay": self.delay, "r": self.r, "curve_coefs": len(self.curve),
                "level_lo": self.level_lo, "level_hi": self.level_hi, "level_coefs": len(self.bias),
                "oversampling": self.oversampling}

    def tensors(self):
        return {"curve": self.curve, "bias": self.bias, "offset": self.offset}

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        curve, bias, offset = tensors["curve"], tensors["bias"], tensors["offset"]
        if curve.shape != (config["curve_coefs"],) or bias.shape != (config["level_coefs"],) \
                or offset.shape != bias.shape:
            raise ValueError("bias curve tensor shapes do not match the manifest")
        if config["power"] not in (1, 2) or not 0 <= config["delay"] <= 4096:
            raise ValueError("bias curve detector settings are out of range")
        return cls(sample_rate, power=config["power"], attack_s=config["attack_s"],
                   release_s=config["release_s"], delay=config["delay"], r=config["r"], curve=curve,
                   level_lo=config["level_lo"], level_hi=config["level_hi"], bias=bias, offset=offset,
                   oversampling=config["oversampling"])
