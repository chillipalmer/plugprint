"""Fit the bias-shifted curve family.

The detector (power, attack, release, level delay) comes from a fitted
level-dependent curve, whose search already finds it. The curve, bias and
offset splines are then fitted together by Levenberg-Marquardt through the
oversampler: the output is linear in the curve and offset coefficients and
smooth in the bias ones, so a few damped Gauss-Newton steps from no bias
converge.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from ..models import dsp
from ..models.bias import BiasCurveModel, envelope, level_basis
from ..models.dynamic import smoothing
from .data import chunks

RANGE_HEADROOM = 1.5
CURVE_SMOOTH = 1e-9
LEVEL_SMOOTH = 1e-6
BIAS_RIDGE = 1e-8
LEVEL_HEADROOM = 1.05


@dataclass
class BiasConfig:
    curve_coefs: int = 48
    level_coefs: int = 12
    fit_seconds: float = 16.0
    chunk_s: float = 2.0
    context_s: float = 1.0
    oversampling: int = dsp.OVERSAMPLE
    iterations: int = 12
    seed: int = 0
    balance: bool = True


def _second_difference(n: int) -> np.ndarray:
    d = np.zeros((n - 2, n))
    for i in range(n - 2):
        d[i, i:i + 3] = [1.0, -2.0, 1.0]
    return d.T @ d


class _Problem:
    def __init__(self, data, levels, cfg, spec, r, lo, hi):
        self.data, self.levels, self.cfg, self.spec = data, levels, cfg, spec
        self.r, self.lo, self.hi = r, lo, hi
        self.kx, self.ke = cfg.curve_coefs, cfg.level_coefs

    def split(self, c):
        kx, ke = self.kx, self.ke
        return c[:kx], c[kx:kx + ke], c[kx + ke:]

    def _chunk(self, x, z, c, jac):
        fc, bc, dc = self.split(c)
        U = dsp.up(x, self.spec)
        bz = level_basis(np.repeat(z, self.spec.factor), self.ke, self.lo, self.hi).tocsc()
        V = U + bz @ bc
        curve = dsp.CubicCurve(fc, self.r)
        pred = dsp.down(curve(V) + bz @ dc, self.spec)
        if not jac:
            return pred, None
        bf = dsp.basis(V, self.kx, self.r).tocsc()
        fp = curve.derivative(V)
        J = np.empty((len(x), self.kx + 2 * self.ke))
        for j in range(self.kx):
            col = bf[:, j].toarray().ravel()
            J[:, j] = dsp.down(col, self.spec) if col.any() else 0.0
        for j in range(self.ke):
            col = bz[:, j].toarray().ravel()
            J[:, self.kx + j] = dsp.down(fp * col, self.spec)
            J[:, self.kx + self.ke + j] = dsp.down(col, self.spec)
        return pred, J

    def esr(self, c):
        num = den = 0.0
        for (x, y, m), z in zip(self.data, self.levels):
            pred, _ = self._chunk(x, z, c, False)
            num += float(np.sum(((pred - y) * m) ** 2))
            den += float(np.sum((y * m) ** 2))
        return num / (den or 1.0)

    def normal(self, c):
        k = self.kx + 2 * self.ke
        A, b = np.zeros((k, k)), np.zeros(k)
        for (x, y, m), z in zip(self.data, self.levels):
            pred, J = self._chunk(x, z, c, True)
            Jm = J * m[:, None]
            A += Jm.T @ Jm
            b += Jm.T @ ((y - pred) * m)
        return A, b

    def penalty(self, scale):
        kx, ke = self.kx, self.ke
        P = np.zeros((kx + 2 * ke,) * 2)
        P[:kx, :kx] = CURVE_SMOOTH * scale * _second_difference(kx)
        sl_b, sl_d = slice(kx, kx + ke), slice(kx + ke, kx + 2 * ke)
        P[sl_b, sl_b] = LEVEL_SMOOTH * scale * _second_difference(ke) + BIAS_RIDGE * scale * np.eye(ke)
        P[sl_d, sl_d] = LEVEL_SMOOTH * scale * _second_difference(ke)
        return P


def fit_bias(train_pairs, sample_rate: int, cfg: BiasConfig, start, progress=None) -> BiasCurveModel:
    """start: a fitted level-dependent model (or bias model) whose detector is kept."""
    say = progress or (lambda m: None)
    fs = sample_rate
    spec = dsp.OversamplerSpec(fs, cfg.oversampling)
    context = int(cfg.context_s * fs) + 4 * spec.latency
    data = chunks(train_pairs, cfg.fit_seconds, cfg.chunk_s, context, fs, cfg.seed, cfg.balance, rank="rms")
    power, ta, tr, delay = start.power, start.attack_s, start.release_s, start.delay
    att, rel = smoothing(ta, fs), smoothing(tr, fs)
    levels = []
    for x, _, _ in data:
        z, _ = envelope(x, power, att, rel)
        if delay:
            z = np.concatenate([np.zeros(delay), z[:-delay]])
        levels.append(z)
    scored = np.concatenate([z[m > 0] for z, (_, _, m) in zip(levels, data)])
    # Beyond the top of the training envelopes the bias and offset continue
    # straight (see the model).
    lo, hi = 0.0, LEVEL_HEADROOM * float(scored.max()) or 1.0
    r = RANGE_HEADROOM * max(float(np.max(np.abs(dsp.up(x, spec)))) for x, _, _ in data)
    prob = _Problem(data, levels, cfg, spec, r, lo, hi)
    # Start from the identity curve (coefficients at the Greville points),
    # no bias and no offset.
    t = dsp.knots(cfg.curve_coefs, r)
    c = np.concatenate([[t[j + 1:j + 4].mean() for j in range(cfg.curve_coefs)],
                        np.zeros(2 * cfg.level_coefs)])
    esr = prob.esr(c)
    lam = 1e-3
    t0 = time.monotonic()
    for it in range(cfg.iterations):
        A, b = prob.normal(c)
        scale = float(np.trace(A)) / len(b) or 1.0
        P = prob.penalty(scale)
        improved = False
        while lam <= 1e3:
            M = A + P + lam * np.diag(np.diag(A) + 1e-12 * scale)
            step = linalg.solve(M, b - P @ c, assume_a="pos")
            trial = c + step
            e = prob.esr(trial)
            if e < esr:
                c, improved = trial, esr - e > 1e-3 * esr
                esr = e
                lam = max(lam / 3.0, 1e-7)
                break
            lam *= 5.0
        say(f"bias iteration {it + 1}/{cfg.iterations}: train ESR {esr:.3e} ({time.monotonic() - t0:.0f} s)")
        if not improved and it >= 3:
            break
    fc, bc, dc = prob.split(c)
    return BiasCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=delay, r=r, curve=fc,
                          level_lo=lo, level_hi=hi, bias=bc, offset=dc, oversampling=cfg.oversampling)
