"""Fit the lookahead gain family.

1. Lookahead and peak window: score each candidate by the exact least-squares
   static gain with no smoothing, which already lines peaks up with the
   delayed audio.
2. Attack and release on a grid, then polished. For given smoothing times the
   gain is linear in the static gain's coefficients once it is known which
   samples are attack and which release, so each score alternates exact
   least squares (gain held to 0 .. GAIN_MAX) with recomputing that pattern,
   and scores the model's own playback: a solve under a frozen pattern can
   fit that pattern with wild gains that the model never plays back.
3. The final solve moves level knots towards the static gain's knee and
   tries a hard corner there.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize, signal

from ..models.dynamic import smoothing
from ..models.lookahead import GAIN_MAX, GAIN_MAX_DB, LookaheadGainModel, gain_basis, peak_levels, smooth_gain
from .data import chunks
from .dynamic import LEVEL_LOW_PERCENTILE, LEVEL_SPAN_DB, _kink_unit, _level_penalty

ATTACK_GRID_S = (0.0, 0.0001, 0.0005, 0.002, 0.01)
RELEASE_GRID_S = tuple(float(v) for v in np.geomspace(0.002, 1.0, 19))
PATTERN_PASSES = 3
NEIGHBOUR_ROUNDS = 3      # times the final fit may move the lookahead a sample or two
POLISH_ITER = 30


@dataclass
class LookaheadConfig:
    level_coefs: int = 24
    fit_seconds: float = 16.0
    search_seconds: float = 6.0
    chunk_s: float = 2.0
    context_s: float = 1.0
    seed: int = 0
    #: lookahead the measurement suggests (samples); candidates are searched around it
    lookahead_hint: int = 0
    max_lookahead: int = 512
    balance: bool = True
    time_limit_s: float = float("inf")


class _OutOfTime(Exception):
    pass


def _shift(data, d):
    """Delay each chunk's target and mask by d samples: the model's output
    lags its input by its lookahead."""
    if not d:
        return data
    return [(x, _delayed(y, d), _delayed(m, d)) for x, y, m in data]


def _delayed(x, d):
    return x if not d else np.concatenate([np.zeros(d), x[:-d]])


def _range(levels):
    lv = np.concatenate(levels)
    hi = float(lv.max()) + 1.0
    lo = max(float(np.percentile(lv, LEVEL_LOW_PERCENTILE)), hi - LEVEL_SPAN_DB)
    return lo, max(hi, lo + 6.0)


def _ltv(V: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """g[n] = k[n] g[n-1] + (1 - k[n]) v[n] for every column of V, from zero
    state, run by run of constant k."""
    out = np.empty_like(V)
    n = len(ks)
    edges = np.flatnonzero(np.diff(ks)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [n]])
    state = np.zeros(V.shape[1])
    for a, b in zip(starts.tolist(), ends.tolist()):
        k = float(ks[a])
        if k == 0.0:
            out[a:b] = V[a:b]
        else:
            out[a:b], _ = signal.lfilter([1.0 - k], [1.0, -k], V[a:b], axis=0, zi=(k * state)[None, :])
        state = out[b - 1]
    return out


class _Problem:
    """Training chunks prepared for one lookahead and window."""

    def __init__(self, data, d, w, ke):
        self.d, self.w, self.ke = d, w, ke
        self.items = []
        for x, y, m in _shift(data, d):
            self.items.append((_delayed(x, d), y, m, peak_levels(x, w)))
        self.lo, self.hi = _range([lv[m > 0] for _, _, m, lv in self.items])

    def bases(self, unit=None):
        return [gain_basis(lv, self.ke, self.lo, self.hi, unit).toarray() for *_, lv in self.items]

    def playback_esr(self, B, coef, att, rel) -> float:
        """ESR of the model's own playback (static gain held to its range,
        smoothing from unity) on these chunks."""
        err = den = 0.0
        for b, (xd, y, m, _) in zip(B, self.items):
            g, _, _ = smooth_gain(np.clip(b @ coef, 0.0, GAIN_MAX), att, rel)
            r = (y - xd * g) * m
            err += float(r @ r)
            den += float(np.sum((y * m) ** 2))
        return err / (den or 1.0)

    def solve(self, att, rel, coef=None, unit=None, passes=PATTERN_PASSES, B=None):
        """Least-squares static gain for the given smoothing; returns (coef,
        ESR of the resulting model's playback).

        Each pass freezes which samples are attack and which release (from
        the current gain) and solves for the gain exactly under that
        pattern. The new gain changes the pattern, so a pass's step is only
        taken, damped if need be, when the playback ESR improves."""
        B = self.bases(unit) if B is None else B
        if coef is None:
            coef = self._solve([(b, None) for b in B], unit)[0]
        err = self.playback_esr(B, coef, att, rel)
        for _ in range(passes):
            cols = []
            for b, (x, _, _, _) in zip(B, self.items):
                _, ks, _ = smooth_gain(np.clip(b @ coef, 0.0, GAIN_MAX), att, rel)
                cols.append((b, ks))
            new = self._solve(cols, unit)[0]
            for frac in (1.0, 0.5, 0.25):
                cand = coef + frac * (new - coef)
                e = self.playback_esr(B, cand, att, rel)
                if e < err * (1 - 1e-6):
                    break
            else:
                break
            coef, err = cand, e
        return coef, err

    def _solve(self, cols, unit):
        k = self.ke
        G, g, den = np.zeros((k, k)), np.zeros(k), 0.0
        mats = []
        for (b, ks), (xd, y, m, _) in zip(cols, self.items):
            C = b if ks is None else _ltv(b, ks)
            F = C * (xd * m)[:, None]
            # Smoothing starts at unity gain, not zero: carry that decay as a
            # known term.
            off = 0.0 if ks is None else np.cumprod(ks) * xd
            t = (y - off) * m
            G += F.T @ F
            g += F.T @ t
            den += float(np.sum((y * m) ** 2))
            mats.append((F, t))
        scale = np.trace(G) / k or 1.0
        A = G + _level_penalty(np.diag(G).copy(), scale)
        sc = 1.0 / np.sqrt(np.maximum(np.diag(A), 1e-300))
        As, gs = A * sc[:, None] * sc[None, :], g * sc
        c = sc * linalg.solve(As, gs, assume_a="pos")
        if c.min() < 0.0 or c.max() > GAIN_MAX:
            # B-spline coefficients in 0 .. GAIN_MAX keep the gain there:
            # the same quadratic, as bounded least squares on its Cholesky
            # factor.
            R = linalg.cholesky(As)
            z = linalg.solve_triangular(R, gs, trans="T")
            u = optimize.lsq_linear(R, z, bounds=(0.0, GAIN_MAX / sc), method="bvls").x
            c = sc * u
        err = sum(float(np.sum((F @ c - t) ** 2)) for F, t in mats)
        return c, err / (den or 1.0)


    def solve_db(self, att, rel, start, unit=None, iters=8):
        """Refine a static gain held in dB (gain = 10^(spline / 20)) by
        Gauss-Newton. A hard knee is then a straight line either side of a
        corner, which a cubic with a triple knot represents exactly. `start`
        is (coef, unit, in_db) of an earlier static gain. Returns (coef, ESR)."""
        B = self.bases(unit)
        k = self.ke
        c0, u0, in_db = start
        B0 = B if u0 is unit or (u0 is not None and unit is not None and np.array_equal(u0, unit)) \
            else self.bases(u0)
        # Start: the earlier gain, in dB, by weighted least squares.
        A, rhs = np.zeros((k, k)), np.zeros(k)
        for b, b0, (_, _, m, _) in zip(B, B0, self.items):
            sdb = b0 @ c0 if in_db else 20 * np.log10(np.maximum(b0 @ c0, 1e-6))
            wts = (m > 0).astype(float)
            A += (b * wts[:, None]).T @ b
            rhs += (b * wts[:, None]).T @ sdb
        c = linalg.solve(A + 1e-9 * np.trace(A) / k * np.eye(k), rhs, assume_a="pos")

        def evaluate(c, want_jac=False):
            err = den = 0.0
            JtJ, Jtr = np.zeros((k, k)), np.zeros(k)
            for b, (xd, y, m, _) in zip(B, self.items):
                sdb = b @ c
                G0 = 10 ** (np.minimum(sdb, GAIN_MAX_DB) / 20)
                g, ks, _ = smooth_gain(G0, att, rel)
                r = (y - xd * g) * m
                err += float(r @ r)
                den += float(np.sum((y * m) ** 2))
                if want_jac:
                    J = _ltv(b * (G0 * (np.log(10) / 20) * (sdb < GAIN_MAX_DB))[:, None], ks) * (xd * m)[:, None]
                    JtJ += J.T @ J
                    Jtr += J.T @ r
            return err / (den or 1.0), JtJ, Jtr

        err, JtJ, Jtr = evaluate(c, True)
        for _ in range(iters):
            scale = np.trace(JtJ) / k or 1.0
            P = _level_penalty(np.diag(JtJ).copy(), scale)
            M = JtJ + P
            sc = 1.0 / np.sqrt(np.maximum(np.diag(M), 1e-300))
            step = sc * linalg.solve(M * sc[:, None] * sc[None, :], (Jtr - P @ c) * sc, assume_a="pos")
            for frac in (1.0, 0.5, 0.25):
                e_new = evaluate(c + frac * step)[0]
                if e_new < err:
                    break
            else:
                break
            improved = (err - e_new) / err
            c = c + frac * step
            err, JtJ, Jtr = evaluate(c, True)
            if improved < 1e-3:
                break
        return c, err


def _neighbours(data, d, w, ta, tr, best, cfg, fs):
    """A lookahead and window within two samples of (d, w), and an attack
    (the current one or instant), that fit better with the same release and
    static gain shape; (d, w, attack) or None.

    A slightly slower attack over a slightly longer window can beat the
    right window at a coarse release, and the polish never returns an attack
    to instant, so instant attack is tried at each neighbour too."""
    esr, coef, unit, gain_db = best
    rel = smoothing(tr, fs)
    attacks = [ta] + ([0.0] if ta > 0.0 else [])
    found, top = None, esr
    for dd in range(d - 2, d + 3):
        for ww in {dd if w == d else w, w}:
            if not (0 <= dd <= cfg.max_lookahead and 0 <= ww <= cfg.max_lookahead):
                continue
            p = _Problem(data, dd, ww, cfg.level_coefs)
            for a in attacks:
                if (dd, ww, a) == (d, w, ta):
                    continue
                if gain_db:
                    e = p.solve_db(smoothing(a, fs), rel, (coef, unit, True), unit, iters=3)[1]
                else:
                    e = p.solve(smoothing(a, fs), rel, unit=unit)[1]
                if e < top:
                    found, top = (dd, ww, a), e
    return found


def _candidates(hint: int, cap: int) -> list[int]:
    near = range(max(0, hint - 16), min(cap, hint + 16) + 1, 2)
    coarse = range(0, cap + 1, 32)
    return sorted(set(near) | set(coarse))


def fit_lookahead(train_pairs, sample_rate: int, cfg: LookaheadConfig, progress=None,
                  start: LookaheadGainModel | None = None) -> LookaheadGainModel:
    """With `start`, keep its lookahead, window and smoothing and refit only
    the static gain (a later round that only adds level resolution)."""
    say = progress or (lambda m: None)
    fs = sample_rate
    deadline = time.monotonic() + cfg.time_limit_s
    ctx = int(cfg.context_s * fs) + cfg.max_lookahead
    search = chunks(train_pairs, cfg.search_seconds, cfg.chunk_s, ctx, fs, cfg.seed, cfg.balance, rank="rms")
    data = chunks(train_pairs, cfg.fit_seconds, cfg.chunk_s, ctx, fs, cfg.seed, cfg.balance, rank="rms")
    ke = cfg.level_coefs
    if start is not None:
        return _final(data, start.lookahead, start.window, start.attack_s, start.release_s, cfg, fs, say,
                      deadline)

    # 1. Lookahead and window, with an instant gain.
    scores = {}
    for d in _candidates(cfg.lookahead_hint, cfg.max_lookahead):
        for w in sorted({0, d}):
            p = _Problem(search, d, w, ke)
            scores[(d, w)] = p._solve([(b, None) for b in p.bases()], None)[1]
    (d, w) = min(scores, key=scores.get)
    for step in (8, 4, 2, 1):
        for dd in (d - step, d + step):
            for ww in sorted({0, dd}) if dd >= 0 else ():
                if dd <= cfg.max_lookahead and (dd, ww) not in scores:
                    p = _Problem(search, dd, ww, ke)
                    scores[(dd, ww)] = p._solve([(b, None) for b in p.bases()], None)[1]
        d, w = min(scores, key=scores.get)
    say(f"lookahead {d} samples, peak window {w}: instant ESR {scores[(d, w)]:.3e}")

    # 2. Attack and release on a grid, then lookahead and window again with
    # that smoothing (the instant gain cannot hold a peak's gain down, so it
    # prefers a longer window), until the lookahead settles.
    # Lookahead and smoothing trade off against each other (a slower attack
    # over a longer window looks like an instant one over the right window),
    # so try a coarse smoothing grid at each likely lookahead first.
    coarse = []
    likely = sorted(scores, key=scores.get)[:4]
    likely += [c for c in ((cfg.lookahead_hint, cfg.lookahead_hint), (cfg.lookahead_hint, 0))
               if c not in likely and 0 <= c[0] <= cfg.max_lookahead]
    for dd, ww in likely:
        p = _Problem(search, dd, ww, ke)
        Bp = p.bases()
        for ta, tr in itertools.product(ATTACK_GRID_S, RELEASE_GRID_S[::3]):
            if ta <= tr:
                coarse.append((p.solve(smoothing(ta, fs), smoothing(tr, fs), B=Bp, passes=2)[1], dd, ww))
    _, d, w = min(coarse)
    say(f"lookahead {d} samples, peak window {w}: coarse ESR {min(coarse)[0]:.3e}")
    full_scores = {}
    for _ in range(3):
        prob = _Problem(search, d, w, ke)
        B = prob.bases()
        grid = []
        for ta, tr in itertools.product(ATTACK_GRID_S, RELEASE_GRID_S):
            if ta <= tr:
                grid.append((prob.solve(smoothing(ta, fs), smoothing(tr, fs), B=B, passes=2)[1], ta, tr))
        grid.sort()
        e0, ta, tr = grid[0]
        say(f"lookahead grid: attack {ta * 1e3:.2f} ms, release {tr * 1e3:.1f} ms, ESR {e0:.3e}")
        att0, rel0 = smoothing(ta, fs), smoothing(tr, fs)
        full_scores = {}

        def dw_score(dd, ww):
            if (dd, ww) not in full_scores:
                full_scores[(dd, ww)] = _Problem(search, dd, ww, ke).solve(att0, rel0, passes=2)[1]
            return full_scores[(dd, ww)]

        start = (d, w)
        near = [(d, w)] + sorted(scores, key=scores.get)[:4] + [(cfg.lookahead_hint, cfg.lookahead_hint),
                                                                (cfg.lookahead_hint, 0)]
        for dd, ww in near:
            if 0 <= dd <= cfg.max_lookahead:
                dw_score(dd, ww)
        d, w = min(full_scores, key=full_scores.get)
        for step in (16, 8, 4, 2, 1):
            improved = True
            while improved:
                improved = False
                for dd in (d - step, d + step):
                    if not 0 <= dd <= cfg.max_lookahead:
                        continue
                    for ww in sorted({0, dd} | ({w} if w != d else set())):
                        if dw_score(dd, ww) < dw_score(d, w):
                            d, w, improved = dd, ww, True
        say(f"lookahead {d} samples, peak window {w}: ESR {full_scores[(d, w)]:.3e}")
        if (d, w) == start or time.monotonic() > deadline:
            break
    e0 = full_scores[(d, w)]
    prob = _Problem(search, d, w, ke)
    B = prob.bases()
    best = [e0, (ta, tr)]

    def score(v):
        if time.monotonic() > deadline:
            raise _OutOfTime
        a, r = (0.0 if ta == 0.0 else float(np.exp(v[0]))), float(np.exp(v[-1]))
        if a > r:
            return np.inf
        e = prob.solve(smoothing(a, fs), smoothing(r, fs), B=B)[1]
        if e < best[0]:
            best[:] = [e, (a, r)]
        return e

    x0 = np.log([tr]) if ta == 0.0 else np.log([ta, tr])
    try:
        optimize.minimize(score, x0, method="Nelder-Mead",
                          options={"maxiter": POLISH_ITER, "xatol": 0.002, "fatol": e0 * 1e-4})
    except _OutOfTime:
        say("lookahead polish stopped at the time limit")
    ta, tr = best[1]
    say(f"lookahead polish: attack {ta * 1e3:.3f} ms, release {tr * 1e3:.2f} ms, ESR {best[0]:.3e}")

    model = _final(data, d, w, ta, tr, cfg, fs, say, deadline)
    hint = cfg.lookahead_hint
    if 0 < hint <= cfg.max_lookahead and time.monotonic() < deadline:
        # The search set is short, and there a slightly slow attack over a
        # longer window can beat the right lookahead with an instant one
        # (whose static gain converges more slowly). So a second candidate
        # starts from the measured lookahead with instant attack, walks the
        # lookahead downhill on the full set, and the better model is kept.
        try:
            other = _from_hint(data, hint, tr, cfg, fs, say, deadline)
        except _OutOfTime:
            say("lookahead check from the measured lookahead stopped at the time limit")
            other = None
        if other is not None:
            e_main, e_other = chunk_esr(model, data), chunk_esr(other, data)
            say(f"lookahead {model.lookahead} vs {other.lookahead} (from the measured lookahead): "
                f"train ESR {e_main:.3e} vs {e_other:.3e}")
            if e_other < e_main:
                model = other
    return model


def chunk_esr(model: LookaheadGainModel, data) -> float:
    """ESR of a model's playback on training chunks (x, y, weight), the
    target and weights delayed by the model's latency."""
    num = den = 0.0
    d = model.latency
    for x, y, m in data:
        model.reset()
        yd, md = _delayed(y, d), _delayed(m, d)
        r = (yd - model.process(x)) * md
        num += float(r @ r)
        den += float(np.sum((yd * md) ** 2))
    return num / (den or 1.0)


def _from_hint(data, hint, tr, cfg, fs, say, deadline):
    """The lookahead (window = lookahead, instant attack) found by walking
    downhill from `hint` on the full set, with the release polished at each
    lookahead; then the final fit there. None when out of time."""
    ke = cfg.level_coefs
    lo_r, hi_r = np.log(RELEASE_GRID_S[0]), np.log(RELEASE_GRID_S[-1])
    cache = {}

    def at(d):
        if d not in cache:
            if time.monotonic() > deadline:
                raise _OutOfTime
            p = _Problem(data, d, d, ke)
            B = p.bases()
            res = optimize.minimize_scalar(
                lambda v: p.solve(0.0, smoothing(float(np.exp(v)), fs), B=B, passes=2)[1],
                bounds=(max(lo_r, np.log(tr) - 1.5), min(hi_r, np.log(tr) + 1.5)), method="bounded",
                options={"maxiter": 10, "xatol": 0.01})
            cache[d] = (float(res.fun), float(np.exp(res.x)))
        return cache[d][0]

    d = hint
    for step in (8, 4, 2, 1):
        improved = True
        while improved:
            improved = False
            for dd in (d - step, d + step):
                if 1 <= dd <= cfg.max_lookahead and at(dd) < at(d):
                    d, improved = dd, True
    say(f"lookahead from the measured {hint}: {d} samples, instant attack, release {cache[d][1] * 1e3:.1f} ms, "
        f"ESR {cache[d][0]:.3e}")
    return _final(data, d, d, 0.0, cache[d][1], cfg, fs, say, deadline)


def _final(data, d, w, ta, tr, cfg, fs, say, deadline):
    """3. The static gain on the full set, as a linear gain and held in dB,
    each with and without a hard corner at its knee, then the smoothing
    times polished with the best of them; twice, since a better knee sharpens
    the smoothing times and the other way round."""
    ke = cfg.level_coefs
    full = _Problem(data, d, w, ke)
    lvl = np.linspace(full.lo, full.hi, 2001)

    def knee(c, unit):
        G = gain_basis(lvl, ke, full.lo, full.hi, unit) @ c
        return float(np.argmax(np.abs(np.gradient(np.gradient(G)))) / 2000)

    def corner_search(solve, w0):
        tried = {}

        def f(v):
            if time.monotonic() > deadline:
                raise _OutOfTime
            u = _kink_unit(ke, v)
            if u is None:
                return np.inf
            if v not in tried:
                c, e = solve(u)
                tried[v] = (e, c, u)
            return tried[v][0]

        try:
            optimize.minimize_scalar(f, bounds=(w0 - 0.05, w0 + 0.05), method="bounded",
                                     options={"xatol": 1e-4, "maxiter": 12})
        except _OutOfTime:
            say("lookahead corner search stopped at the time limit")
        return min(tried.values(), key=lambda t: t[0]) if tried else None

    def shapes(ta, tr):
        """Best static gain for fixed smoothing: (ESR, coef, unit, in_db)."""
        att, rel = smoothing(ta, fs), smoothing(tr, fs)
        coef, esr = full.solve(att, rel)
        say(f"lookahead gain: train ESR {esr:.3e}")
        best = (esr, coef, None, False)
        if time.monotonic() < deadline:
            found = corner_search(lambda u: full.solve(att, rel, unit=u), knee(coef, None))
            if found is not None:
                say(f"lookahead corner: train ESR {found[0]:.3e}")
                best = min(best, (*found, False), key=lambda t: t[0])
        # The same static gain held in dB: a compressor's or limiter's knee
        # is a corner between straight lines there.
        if time.monotonic() < deadline:
            cdb, edb = full.solve_db(att, rel, (coef, None, False))
            say(f"lookahead gain in dB: train ESR {edb:.3e}")
            best = min(best, (edb, cdb, None, True), key=lambda t: t[0])
            if time.monotonic() < deadline:
                found = corner_search(lambda u: full.solve_db(att, rel, (cdb, None, True), u), knee(cdb, None))
                if found is not None:
                    say(f"lookahead corner in dB: train ESR {found[0]:.3e}")
                    best = min(best, (*found, True), key=lambda t: t[0])
        return best

    def polish(ta, tr, best):
        esr, coef, unit, gain_db = best
        seen = {}

        def score(v):
            if time.monotonic() > deadline:
                raise _OutOfTime
            key = tuple(np.round(v, 6))
            if key not in seen:
                a = 0.0 if ta == 0.0 else float(np.exp(v[0]))
                r = float(np.exp(v[-1]))
                if a > r:
                    return np.inf
                if gain_db:
                    c, e = full.solve_db(smoothing(a, fs), smoothing(r, fs), (coef, unit, True), unit, iters=4)
                else:
                    c, e = full.solve(smoothing(a, fs), smoothing(r, fs), unit=unit)
                seen[key] = (e, c, a, r)
            return seen[key][0]

        x0 = np.log([tr]) if ta == 0.0 else np.log([ta, tr])
        try:
            optimize.minimize(score, x0, method="Nelder-Mead",
                              options={"maxiter": 16, "xatol": 1e-4, "fatol": esr * 1e-3, "initial_simplex":
                                       np.vstack([x0, x0 + np.diag(np.full(len(x0), 0.02))])})
        except _OutOfTime:
            say("lookahead final polish stopped at the time limit")
        if seen:
            e1, c1, a1, r1 = min(seen.values(), key=lambda t: t[0])
            if e1 < esr:
                say(f"lookahead polish on the full set: attack {a1 * 1e3:.3f} ms, release {r1 * 1e3:.2f} ms, "
                    f"train ESR {e1:.3e}")
                return a1, r1, (e1, c1, unit, gain_db)
        return ta, tr, best

    best = shapes(ta, tr)
    kept = None      # the best state seen: a move can end worse than where it started
    for i in range(NEIGHBOUR_ROUNDS + 1):
        if time.monotonic() > deadline:
            break
        ta, tr, best = polish(ta, tr, best)
        if kept is None or best[0] < kept[0][0]:
            kept = (best, d, w, ta, tr, full)
        if i == NEIGHBOUR_ROUNDS or time.monotonic() > deadline:
            break
        if i == 0:
            best = min(best, shapes(ta, tr), key=lambda t: t[0])
        if time.monotonic() > deadline:
            break
        # The search set's less exact static gain, or a coarse release, can
        # put the lookahead a sample or two out; check the neighbours with
        # this one's shape and the polished release, until it settles.
        moved = _neighbours(data, d, w, ta, tr, best, cfg, fs)
        if moved is None:
            break
        d, w, ta = moved
        say(f"lookahead moved to {d} samples, peak window {w}, attack {ta * 1e3:.3f} ms")
        full = _Problem(data, d, w, ke)
        lvl = np.linspace(full.lo, full.hi, 2001)
        best = shapes(ta, tr)
    if kept is not None and kept[0][0] < best[0]:
        best, d, w, ta, tr, full = kept
    esr, coef, unit, gain_db = best
    return LookaheadGainModel(fs, lookahead=d, window=w, attack_s=ta, release_s=tr, level_lo=full.lo,
                              level_hi=full.hi, coef=coef, level_unit=unit, gain_db=gain_db)
