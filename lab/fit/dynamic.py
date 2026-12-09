"""Fit the level-dependent curve family.

1. Search detector settings (peak or RMS, attack, release) on a grid at the
   base rate, scoring each by the exact least-squares surface it allows.
2. Polish attack and release with Nelder-Mead on their logarithms.
3. With oversampling, choose the level delay that lines the held level up
   with the oversampled input, then solve the surface through the resamplers.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize

from ..models import dsp
from ..models.dynamic import LEVEL_FLOOR_DB, DynamicCurveModel, design, detector, level_db, smoothing, tensor_columns
from .data import chunks

# Release needs a fine grid: a compressor's error has a narrow dip (about
# +/-15%) around its true release, with broad false basins elsewhere.
ATTACK_GRID_S = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
RELEASE_GRID_S = tuple(float(v) for v in np.geomspace(0.002, 1.0, 35))
POLISH_STARTS = 3
RANGE_HEADROOM = 1.25
LEVEL_SPAN_DB = 60.0


@dataclass
class DynConfig:
    input_coefs: int = 24
    level_coefs: int = 16
    fit_seconds: float = 16.0
    search_seconds: float = 6.0
    chunk_s: float = 2.0
    context_s: float = 1.0
    oversampling: int = dsp.OVERSAMPLE
    seed: int = 0


def _penalty(kx: int, ke: int, support: np.ndarray, scale: float) -> np.ndarray:
    """Second-difference smoothing along both axes, much stronger where the
    data barely touches a coefficient."""
    P = np.zeros((kx * ke, kx * ke))
    weak = support < 1e-6 * support.max()
    idx = np.arange(kx * ke).reshape(kx, ke)
    for line in itertools.chain(idx, idx.T):
        for j in range(len(line) - 2):
            cols = line[j:j + 3]
            w = 1e-2 if weak[cols].any() else 1e-9
            d = np.array([1.0, -2.0, 1.0])
            P[np.ix_(cols, cols)] += w * scale * np.outer(d, d)
    P[np.diag_indices_from(P)] += 1e-10 * scale
    return P


def _solve(rows, kx, ke):
    """rows: list of (F, y, mask) with F (n, kx*ke). Returns (coef, ESR)."""
    k = kx * ke
    G = np.zeros((k, k))
    g = np.zeros(k)
    den = 0.0
    for F, y, m in rows:
        Fm = F.multiply(m[:, None]).tocsr() if hasattr(F, "multiply") else F * m[:, None]
        G += np.asarray((Fm.T @ Fm).todense() if hasattr(Fm, "todense") else Fm.T @ Fm)
        g += np.asarray(Fm.T @ (y * m)).ravel()
        den += float(np.sum((y * m) ** 2))
    support = np.diag(G).copy()
    scale = np.trace(G) / k or 1.0
    c = linalg.solve(G + _penalty(kx, ke, support, scale), g, assume_a="pos")
    err = sum(float(np.sum(((F @ c) - y) ** 2 * m ** 2)) for F, y, m in rows)
    return c.reshape(kx, ke), err / (den or 1.0)


def _levels(x, power, ta, tr, fs):
    env, _ = detector(x, power, smoothing(ta, fs), smoothing(tr, fs))
    return level_db(env, power)


def _range(data, power, ta, tr, fs):
    lv = np.concatenate([_levels(x, power, ta, tr, fs)[m > 0] for x, _, m in data])
    hi = float(lv.max()) + 1.0
    # Spend level resolution on the top LEVEL_SPAN_DB, where level-dependent
    # behaviour lives; quieter levels share the lowest knot.
    lo = max(float(np.percentile(lv, 0.5)), hi - LEVEL_SPAN_DB)
    return lo, max(hi, lo + 6.0)


def _base_rate_score(data, power, ta, tr, cfg, fs, r):
    lo, hi = _range(data, power, ta, tr, fs)
    rows = []
    for x, y, m in data:
        bx, be = design(x, _levels(x, power, ta, tr, fs), cfg.input_coefs, cfg.level_coefs, r, lo, hi)
        rows.append((tensor_columns(bx, be), y, m))
    return _solve(rows, cfg.input_coefs, cfg.level_coefs)[1]


def _os_rows(data, power, ta, tr, delay, cfg, fs, r, lo, hi, spec):
    rows = []
    kx, ke = cfg.input_coefs, cfg.level_coefs
    for x, y, m in data:
        lvl = _levels(x, power, ta, tr, fs)
        if delay:
            lvl = np.concatenate([np.full(delay, LEVEL_FLOOR_DB), lvl[:-delay]])
        U = dsp.up(x, spec)
        bx, be = design(U, np.repeat(lvl, spec.factor), kx, ke, r, lo, hi)
        T = tensor_columns(bx, be).tocsc()
        F = np.empty((len(x), kx * ke))
        for j in range(kx * ke):
            col = T[:, j].toarray().ravel()
            F[:, j] = dsp.down(col, spec) if col.any() else 0.0
        rows.append((F, y, m))
    return rows


def fit_dynamic(train_pairs, sample_rate: int, cfg: DynConfig, progress=None,
                start: DynamicCurveModel | None = None) -> DynamicCurveModel:
    """With `start`, keep its detector and level delay and refit only the
    surface (used when a later round only adds surface resolution)."""
    say = progress or (lambda m: None)
    fs = sample_rate
    spec = dsp.OversamplerSpec(fs, cfg.oversampling) if cfg.oversampling > 1 else None
    context = int(cfg.context_s * fs) + (4 * spec.latency if spec else 0)
    search = chunks(train_pairs, cfg.search_seconds, cfg.chunk_s, context, fs, cfg.seed)
    data = chunks(train_pairs, cfg.fit_seconds, cfg.chunk_s, context, fs, cfg.seed)
    r = RANGE_HEADROOM * max(float(np.max(np.abs(x))) for x, _, _ in search + data)
    if start is not None:
        power, ta, tr, d = start.power, start.attack_s, start.release_s, start.delay
        if start.oversampling == 1 and spec:
            # The pairs are delayed for the oversampled model; undo that.
            pl = spec.latency
            data = [(x[:len(x) - pl], y[pl:], m[pl:]) for x, y, m in data]
            spec = None
        lo, hi = _range(data, power, ta, tr, fs)
        rows = (_os_rows(data, power, ta, tr, d, cfg, fs, r, lo, hi, spec) if spec else
                [(tensor_columns(*design(x, _levels(x, power, ta, tr, fs), cfg.input_coefs, cfg.level_coefs,
                                         r, lo, hi)), y, m) for x, y, m in data])
        coef, esr = _solve(rows, cfg.input_coefs, cfg.level_coefs)
        say(f"dynamic surface (detector kept): train ESR {esr:.3e}")
        return DynamicCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=d, r=r, level_lo=lo,
                                 level_hi=hi, coef=coef, oversampling=start.oversampling)

    # 1. Grid over detector settings at the base rate. The base-rate surface
    # cannot match an oversampled target's latency, so search on data shifted
    # back by the model latency (the pairs are delayed by it).
    lat = spec.latency if spec else 0
    base = [(x[:len(x) - lat], y[lat:], m[lat:]) for x, y, m in search] if lat else search
    scores = []
    for power in (1, 2):
        for ta, tr in itertools.product(ATTACK_GRID_S, RELEASE_GRID_S):
            if ta > tr:
                continue
            scores.append((_base_rate_score(base, power, ta, tr, cfg, fs, r), power, ta, tr))
    scores.sort()
    best = scores[0]
    say(f"dynamic grid: power {best[1]}, attack {best[2] * 1e3:.1f} ms, release {best[3] * 1e3:.1f} ms, "
        f"ESR {best[0]:.3e}")

    # 2. Polish attack and release from the best few grid points (the best of
    # each detector power among them), since release in particular is sharp.
    starts = [scores[0]] + [sc for sc in scores[1:] if sc[1] != scores[0][1]][:1]
    starts += [sc for sc in scores[1:] if sc not in starts][:POLISH_STARTS - len(starts)]
    polished = []
    for sc in starts:
        pw = sc[1]
        res = optimize.minimize(
            lambda v: _base_rate_score(base, pw, float(np.exp(v[0])), float(np.exp(v[1])), cfg, fs, r),
            np.log([sc[2], sc[3]]), method="Nelder-Mead",
            options={"maxiter": 40, "xatol": 0.01, "fatol": sc[0] * 1e-3})
        polished.append((float(res.fun), pw, *(float(v) for v in np.exp(res.x))))
    polished.sort()
    for p_ in polished:
        say(f"dynamic polish candidate: power {p_[1]}, attack {p_[2] * 1e3:.2f} ms, release {p_[3] * 1e3:.2f} ms, ESR {p_[0]:.3e}")
    _, power, ta, tr = polished[0]
    best = next(sc for sc in scores if sc[1] == power)
    say(f"dynamic polish: power {power}, attack {ta * 1e3:.2f} ms, release {tr * 1e3:.2f} ms, "
        f"ESR {polished[0][0]:.3e}")

    lo, hi = _range(data, power, ta, tr, fs)
    if not spec:
        rows = []
        for x, y, m in data:
            bx, be = design(x, _levels(x, power, ta, tr, fs), cfg.input_coefs, cfg.level_coefs, r, lo, hi)
            rows.append((tensor_columns(bx, be), y, m))
        coef, esr = _solve(rows, cfg.input_coefs, cfg.level_coefs)
        say(f"dynamic surface: train ESR {esr:.3e}")
        return DynamicCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=0, r=r, level_lo=lo,
                                 level_hi=hi, coef=coef, oversampling=1)

    # 3. Level delay through the oversampler: coarse then fine, on a short set.
    short = search[: max(1, len(search) // 2)]
    tried = {}

    def score(d):
        if d not in tried:
            tried[d] = _solve(_os_rows(short, power, ta, tr, d, cfg, fs, r, lo, hi, spec),
                              cfg.input_coefs, cfg.level_coefs)[1]
        return tried[d]

    coarse = sorted({int(round(v)) for v in np.linspace(0, spec.latency, 5)}, key=score)[0]
    for step in (8, 4, 2, 1):
        for d in (coarse - step, coarse + step):
            if 0 <= d <= spec.latency and score(d) < score(coarse):
                coarse = d
    say(f"dynamic delay {coarse}: ESR {score(coarse):.3e}")
    # The base-rate polish can drift, since that surface cannot match an
    # oversampled target exactly; keep the grid point if it is better here.
    grid_rows = _os_rows(short, power, best[2], best[3], coarse, cfg, fs, r, *_range(short, power, best[2], best[3], fs),
                         spec)
    grid_esr = _solve(grid_rows, cfg.input_coefs, cfg.level_coefs)[1]
    if grid_esr < score(coarse):
        ta, tr = best[2], best[3]
        lo, hi = _range(data, power, ta, tr, fs)
        say(f"dynamic keeps the grid detector: ESR {grid_esr:.3e}")
    coef, esr = _solve(_os_rows(data, power, ta, tr, coarse, cfg, fs, r, lo, hi, spec),
                       cfg.input_coefs, cfg.level_coefs)
    say(f"dynamic surface: train ESR {esr:.3e}")
    os_model = DynamicCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=coarse, r=r, level_lo=lo,
                                 level_hi=hi, coef=coef, oversampling=cfg.oversampling)
    # A target that does not band-limit its output (no oversampling inside)
    # keeps content between the passband edge and fs / 2 that the
    # oversampled model removes; the base-rate model keeps it. Score both.
    shifted = [(x[:len(x) - lat], y[lat:], m[lat:]) for x, y, m in data]
    rows = [(tensor_columns(*design(x, _levels(x, power, ta, tr, fs), cfg.input_coefs, cfg.level_coefs,
                                    r, lo, hi)), y, m) for x, y, m in shifted]
    coef1, esr1 = _solve(rows, cfg.input_coefs, cfg.level_coefs)
    say(f"dynamic surface at the base rate: train ESR {esr1:.3e}")
    if esr1 < esr:
        return DynamicCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=0, r=r, level_lo=lo,
                                 level_hi=hi, coef=coef1, oversampling=1)
    return os_model
