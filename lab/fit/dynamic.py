"""Fit the level-dependent curve family.

1. Search detector settings (peak or RMS, attack, release) on a grid at the
   base rate, scoring each by the exact least-squares surface it allows.
2. Polish attack and release with Nelder-Mead on their logarithms.
3. With oversampling, choose the level delay that lines the held level up
   with the oversampled input, then solve the surface through the resamplers.
"""
from __future__ import annotations

import itertools
import time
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
OS_POLISH_ITER = 16
POLISH_STARTS = 3
GRID_SHARE = 0.4        # of the time limit for the detector grid
GRID_MIN_POINTS = 24    # grid points scored whatever the time limit
RANGE_HEADROOM = 1.25
LEVEL_SPAN_DB = 60.0
# Levels below this percentile of the training levels share the lowest knot:
# they are too rare to pin a gain of their own.
LEVEL_LOW_PERCENTILE = 5.0
X_SMOOTH = 1e-4
L_SMOOTH = 1e-6
D_RIDGE = 1.0
X_SLOPE = 1e-4


@dataclass
class DynConfig:
    input_coefs: int = 24
    level_coefs: int = 16
    fit_seconds: float = 16.0
    search_seconds: float = 6.0
    chunk_s: float = 2.0
    context_s: float = 1.0
    oversampling: int = dsp.OVERSAMPLE
    #: oversampler filter (see dsp.make_spec); None is the clean half-band cascade
    os_filter: dict | None = None
    seed: int = 0
    #: weight by 1 / local level so quiet passages are fitted as well as loud
    balance: bool = True
    #: the target makes no even harmonics: hold the gain even in the input
    symmetric: bool = False
    #: the shape does not depend on the input: F = u * g(L), as a compressor's
    gain_only: bool = False
    #: wall-clock limit: past it the detector polishes stop early and keep
    #: the best point so far; the final surface solve always runs
    time_limit_s: float = float("inf")


class _OutOfTime(Exception):
    pass


def _shape(cfg: "DynConfig") -> str:
    return "gain" if cfg.gain_only else "even" if cfg.symmetric else "free"


def _penalty(kx: int, ke: int, support: np.ndarray, scale: float) -> np.ndarray:
    """Second-difference smoothing along both axes. Weights follow the local
    support, because gain coefficients for quiet levels carry tiny but valid
    support (their columns scale with the input); only coefficients the data
    never touches get a strong pull."""
    k = (kx + 1) * ke
    P = np.zeros((k, k))
    untouched = support < 1e-14 * support.max()
    idx = np.arange(kx * ke).reshape(kx, ke)
    extra = np.arange(kx * ke, k)[None, :]          # level-only row: smooth along level only
    d = np.array([1.0, -2.0, 1.0])
    # Along the input axis the gain should only bend where the data insists
    # (a curve's shape), so it is smoothed harder than along the level axis.
    lines = [(line, X_SMOOTH) for line in idx.T] + [(line, L_SMOOTH) for line in itertools.chain(idx, extra)]
    for line, weight in lines:
        # Gain columns near zero input carry almost no support (they scale
        # with the input), so scale the input-axis penalty by its whole line.
        line_scale = float(np.mean(support[line]))
        for j in range(len(line) - 2):
            cols = line[j:j + 3]
            local = line_scale if weight == X_SMOOTH else float(np.mean(support[cols]))
            w = 1e-2 * scale if untouched[cols].any() else weight * local
            P[np.ix_(cols, cols)] += w * np.outer(d, d)
    # A light pull towards a gain that does not depend on the input's sign or
    # size: the odd part of such a dependence makes even harmonics.
    d1 = np.array([1.0, -1.0])
    for line in idx.T:
        line_scale = float(np.mean(support[line]))
        for j in range(len(line) - 1):
            cols = line[j:j + 2]
            if not untouched[cols].any():
                P[np.ix_(cols, cols)] += X_SLOPE * line_scale * np.outer(d1, d1)
    P[np.diag_indices_from(P)] += 1e-9 * support + 1e-16 * scale
    # The level-only term is for targets that add level-dependent offsets;
    # held near zero otherwise, since level ripple through it makes even
    # harmonics a gain-only target does not have.
    P[extra[0], extra[0]] += D_RIDGE * support[extra[0]]
    return P


def _level_penalty(support: np.ndarray, scale: float) -> np.ndarray:
    """Second-difference smoothing of a level-only gain, by local support."""
    ke = len(support)
    P = np.zeros((ke, ke))
    untouched = support < 1e-14 * support.max()
    d = np.array([1.0, -2.0, 1.0])
    for j in range(ke - 2):
        cols = np.arange(j, j + 3)
        w = 1e-2 * scale if untouched[cols].any() else L_SMOOTH * float(np.mean(support[cols]))
        P[np.ix_(cols, cols)] += w * np.outer(d, d)
    P[np.diag_indices_from(P)] += 1e-9 * support + 1e-16 * scale
    return P


def _symmetry_map(kx: int, ke: int) -> np.ndarray:
    """Coefficient map for a gain that is even in the input (S(-u) = S(u),
    knots are symmetric) and no level-only term: full = M @ reduced."""
    half = (kx + 1) // 2
    M = np.zeros(((kx + 1) * ke, half * ke))
    for i in range(kx):
        for j in range(ke):
            M[i * ke + j, min(i, kx - 1 - i) * ke + j] = 1.0
    return M


def _gain_map(kx: int, ke: int) -> np.ndarray:
    """Coefficient map for a gain that depends on level only (B-splines sum
    to one, so equal coefficients along the input give a flat gain) and no
    level-only term: full = M @ reduced."""
    M = np.zeros(((kx + 1) * ke, ke))
    for i in range(kx):
        M[i * ke:(i + 1) * ke] = np.eye(ke)
    return M


def _solve(rows, kx, ke, shape="free"):
    """rows: list of (F, y, mask) with F (n, (kx + 1) * ke); shape is "free",
    "even" or "gain". Returns (coef, ESR)."""
    k = (kx + 1) * ke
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
    # Columns span many orders of magnitude (gain columns scale with the
    # input), so solve the Jacobi-scaled system for accuracy.
    if shape == "gain":
        # Penalise the level-only gain directly: the input-axis penalties
        # (and the strong pull on coefficients no data reaches) do not apply.
        M = _gain_map(kx, ke)
        A, gr = M.T @ G @ M, M.T @ g
        A += _level_penalty(np.diag(A).copy(), scale)
    else:
        A = G + _penalty(kx, ke, support, scale)
        M = _symmetry_map(kx, ke) if shape == "even" else np.eye(k)
        A, gr = M.T @ A @ M, M.T @ g
    sc = 1.0 / np.sqrt(np.maximum(np.diag(A), 1e-300))
    c = M @ (sc * linalg.solve(A * sc[:, None] * sc[None, :], gr * sc, assume_a="pos"))
    err = sum(float(np.sum(((F @ c) - y) ** 2 * m ** 2)) for F, y, m in rows)
    return c.reshape(kx + 1, ke), err / (den or 1.0)


def _base_rows(data, power, ta, tr, cfg, fs, r, lo, hi, unit=None):
    return [(tensor_columns(*design(x, _levels(x, power, ta, tr, fs), cfg.input_coefs, cfg.level_coefs,
                                    r, lo, hi, unit), x), y, m) for x, y, m in data]


def _adapt_level_unit(coef, r, lo, hi, unit, share=0.5, grid=2001):
    """Move level knots towards where the gain or shape bends along the level
    axis (a compressor's knee), as for the static curve's knots."""
    from ..models.dynamic import surface
    ke = coef.shape[1]
    w = np.linspace(0.0, 1.0, grid)
    L = lo + (hi - lo) * w
    dens = np.zeros(grid)
    for xv in r * np.array([-0.6, -0.3, -0.1, -0.03, 0.03, 0.1, 0.3, 0.6]):
        f = surface(np.full(grid, xv), L, coef, r, lo, hi, unit) / abs(xv)
        dens += np.abs(np.gradient(np.gradient(f, L), L))
    dens = np.sqrt(dens)
    cdf_curv = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(w))])
    if not np.isfinite(cdf_curv[-1]) or cdf_curv[-1] <= 0:
        return unit
    cdf = (1 - share) * w + share * cdf_curv / cdf_curv[-1]
    new = np.interp(np.linspace(0.0, 1.0, ke - 2), cdf, w)
    for i in range(1, ke - 2):
        new[i] = max(new[i], new[i - 1] + 1e-4)
    new = np.minimum(new, 1.0 - 1e-4 * np.arange(ke - 3, -1, -1))
    new[0], new[-1] = 0.0, 1.0
    return new


def _solve_adapted(build, cfg, r, lo, hi, say=None, passes=2, deadline=float("inf")):
    """Solve, then move the level knots and solve again; keep the best.
    Past `deadline` only the first solve runs."""
    unit = None
    coef, esr = _solve(build(unit), cfg.input_coefs, cfg.level_coefs, _shape(cfg))
    best = (esr, coef, unit)
    for _ in range(passes):
        if time.monotonic() > deadline:
            if say:
                say("dynamic level knots skipped at the time limit")
            return best
        unit = _adapt_level_unit(coef, r, lo, hi, unit)
        coef, esr = _solve(build(unit), cfg.input_coefs, cfg.level_coefs, _shape(cfg))
        if say:
            say(f"dynamic level knots: train ESR {esr:.3e}")
        if esr < best[0]:
            best = (esr, coef, unit)
    if _shape(cfg) == "gain" and time.monotonic() < deadline:
        best = _try_kink(build, cfg, r, lo, hi, best, say)
    return best


KINK_GAP = 1e-4
KINK_MAX_ESR = 1e-3


def _kink_unit(ke: int, w: float) -> np.ndarray:
    """Uniform level knots plus three nearly coincident ones at w: the cubic
    can then turn a corner there (a hard knee) without ringing either side."""
    w = float(np.clip(w, 0.02, 0.98))
    rest = np.linspace(0.0, 1.0, ke - 5)
    rest = rest[np.abs(rest - w) > 2 * KINK_GAP]
    rest = np.concatenate([rest, np.linspace(0.0, 1.0, ke + 5)[1:-1]])[: ke - 5]
    unit = np.sort(np.concatenate([np.unique(rest)[: ke - 5], [w - KINK_GAP, w, w + KINK_GAP]]))
    if len(unit) != ke - 2 or unit[0] != 0.0 or unit[-1] != 1.0 or np.any(np.diff(unit) <= 0):
        return None
    return unit


def _try_kink(build, cfg, r, lo, hi, best, say=None):
    """For a level-only gain, look for a corner: start where the fitted gain
    bends most and search the corner position; keep it only if it fits better."""
    from ..models.dynamic import surface
    esr0, coef, unit = best
    if esr0 > KINK_MAX_ESR:
        return best        # not a level-only gain: a corner will not rescue it
    w = np.linspace(0.0, 1.0, 2001)
    g = surface(np.full(len(w), 0.1 * r), lo + (hi - lo) * w, coef, r, lo, hi, unit)
    w0 = float(w[np.argmax(np.abs(np.gradient(np.gradient(g))))])
    tried = {}

    def score(v):
        u = _kink_unit(cfg.level_coefs, v)
        if u is None:
            return np.inf
        if v not in tried:
            c, e = _solve(build(u), cfg.input_coefs, cfg.level_coefs, "gain")
            tried[v] = (e, c, u)
        return tried[v][0]

    res = optimize.minimize_scalar(score, bounds=(w0 - 0.03, w0 + 0.03), method="bounded",
                                   options={"xatol": 1e-4, "maxiter": 14})
    found = min(tried.values(), key=lambda t: t[0]) if tried else None
    if found is not None and found[0] < esr0:
        if say:
            say(f"dynamic corner at {lo + (hi - lo) * float(res.x):.2f} dB: train ESR {found[0]:.3e}")
        return found
    return best


def _levels(x, power, ta, tr, fs):
    env, _ = detector(x, power, smoothing(ta, fs), smoothing(tr, fs))
    return level_db(env, power)


def _range(data, power, ta, tr, fs):
    lv = np.concatenate([_levels(x, power, ta, tr, fs)[m > 0] for x, _, m in data])
    hi = float(lv.max()) + 1.0
    # Spend level resolution on the top LEVEL_SPAN_DB, where level-dependent
    # behaviour lives; quieter levels share the lowest knot.
    lo = max(float(np.percentile(lv, LEVEL_LOW_PERCENTILE)), hi - LEVEL_SPAN_DB)
    return lo, max(hi, lo + 6.0)


def _base_rate_score(data, power, ta, tr, cfg, fs, r):
    lo, hi = _range(data, power, ta, tr, fs)
    return _solve(_base_rows(data, power, ta, tr, cfg, fs, r, lo, hi), cfg.input_coefs, cfg.level_coefs, _shape(cfg))[1]


def _os_rows(data, power, ta, tr, delay, cfg, fs, r, lo, hi, spec, unit=None):
    rows = []
    kx, ke = cfg.input_coefs, cfg.level_coefs
    for x, y, m in data:
        lvl = _levels(x, power, ta, tr, fs)
        if delay:
            lvl = np.concatenate([np.full(delay, LEVEL_FLOOR_DB), lvl[:-delay]])
        U = dsp.up(x, spec)
        bx, be = design(U, np.repeat(lvl, spec.factor), kx, ke, r, lo, hi, unit)
        T = tensor_columns(bx, be, U).tocsc()
        F = np.empty((len(x), T.shape[1]))
        for j in range(T.shape[1]):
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
    deadline = time.monotonic() + cfg.time_limit_s

    def timed(fn, best_box):
        """Wrap an objective so it stops a polish once the deadline passes,
        remembering the best point it saw."""
        def f(v):
            if time.monotonic() > deadline:
                raise _OutOfTime
            val = fn(v)
            if val < best_box[0]:
                best_box[0], best_box[1] = val, np.array(v, float)
            return val
        return f

    spec = dsp.make_spec(fs, cfg.oversampling, cfg.os_filter)
    spec = None if isinstance(spec, dsp.IdentitySpec) else spec
    context = int(cfg.context_s * fs) + (4 * spec.latency if spec else 0)
    search = chunks(train_pairs, cfg.search_seconds, cfg.chunk_s, context, fs, cfg.seed, rank="rms")
    data = chunks(train_pairs, cfg.fit_seconds, cfg.chunk_s, context, fs, cfg.seed, cfg.balance, rank="rms")
    r = RANGE_HEADROOM * max(float(np.max(np.abs(x))) for x, _, _ in search + data)
    if start is not None:
        power, ta, tr, d = start.power, start.attack_s, start.release_s, start.delay
        if start.oversampling == 1 and spec:
            # The pairs are delayed for the oversampled model; undo that.
            pl = spec.latency
            data = [(x[:len(x) - pl], y[pl:], m[pl:]) for x, y, m in data]
            spec = None
        lo, hi = _range(data, power, ta, tr, fs)
        build = ((lambda u: _os_rows(data, power, ta, tr, d, cfg, fs, r, lo, hi, spec, u)) if spec else
                 (lambda u: _base_rows(data, power, ta, tr, cfg, fs, r, lo, hi, u)))
        esr, coef, unit = _solve_adapted(build, cfg, r, lo, hi, say, deadline=deadline)
        say(f"dynamic surface (detector kept): train ESR {esr:.3e}")
        return DynamicCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=d, r=r, level_lo=lo,
                                 level_hi=hi, coef=coef, oversampling=start.oversampling, level_unit=unit,
                                 os_filter=start.os_filter)

    # 1. Grid over detector settings at the base rate. The base-rate surface
    # cannot match an oversampled target's latency, so search on data shifted
    # back by the model latency (the pairs are delayed by it).
    lat = spec.latency if spec else 0
    base = [(x[:len(x) - lat], y[lat:], m[lat:]) for x, y, m in search] if lat else search
    # Coarse points first (every fourth release, then every second, then the
    # rest), so a short time limit still leaves a grid that spans the range.
    points = [(power, ta, tr) for power in (1, 2)
              for ta, tr in itertools.product(ATTACK_GRID_S, RELEASE_GRID_S) if ta <= tr]
    points.sort(key=lambda p_: (0 if RELEASE_GRID_S.index(p_[2]) % 4 == 0 else
                                1 if RELEASE_GRID_S.index(p_[2]) % 2 == 0 else 2, p_[2], p_[1], p_[0]))
    grid_end = time.monotonic() + GRID_SHARE * cfg.time_limit_s
    scores = []
    for i, (power, ta, tr) in enumerate(points):
        if i >= GRID_MIN_POINTS and time.monotonic() > grid_end:
            say(f"dynamic grid stopped at {i} of {len(points)} points (time limit)")
            break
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
        box = [sc[0], np.log([sc[2], sc[3]])]
        try:
            optimize.minimize(
                timed(lambda v: _base_rate_score(base, pw, float(np.exp(v[0])), float(np.exp(v[1])), cfg, fs, r),
                      box),
                np.log([sc[2], sc[3]]), method="Nelder-Mead",
                options={"maxiter": 40, "xatol": 0.01, "fatol": sc[0] * 1e-3})
        except _OutOfTime:
            say("dynamic polish stopped at the time limit")
        polished.append((float(box[0]), pw, *(float(v) for v in np.exp(box[1]))))
    polished.sort()
    for p_ in polished:
        say(f"dynamic polish candidate: power {p_[1]}, attack {p_[2] * 1e3:.2f} ms, release {p_[3] * 1e3:.2f} ms, ESR {p_[0]:.3e}")
    _, power, ta, tr = polished[0]
    polish_ta, polish_tr = ta, tr
    best = next(sc for sc in scores if sc[1] == power)
    say(f"dynamic polish: power {power}, attack {ta * 1e3:.2f} ms, release {tr * 1e3:.2f} ms, "
        f"ESR {polished[0][0]:.3e}")

    lo, hi = _range(data, power, ta, tr, fs)
    if not spec:
        esr, coef, unit = _solve_adapted(lambda u: _base_rows(data, power, ta, tr, cfg, fs, r, lo, hi, u),
                                         cfg, r, lo, hi, say, deadline=deadline)
        say(f"dynamic surface: train ESR {esr:.3e}")
        return DynamicCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=0, r=r, level_lo=lo,
                                 level_hi=hi, coef=coef, oversampling=1, level_unit=unit)

    # 3. Level delay through the oversampler: coarse then fine, on a short set.
    short = search[: max(1, len(search) // 2)]
    tried = {}

    def score(d):
        if d not in tried:
            tried[d] = _solve(_os_rows(short, power, ta, tr, d, cfg, fs, r, lo, hi, spec),
                              cfg.input_coefs, cfg.level_coefs, _shape(cfg))[1]
        return tried[d]

    coarse = sorted({int(round(v)) for v in np.linspace(0, spec.latency, 5)}, key=score)[0]
    for step in ((8, 4, 2, 1) if time.monotonic() < deadline else ()):
        for d in (coarse - step, coarse + step):
            if 0 <= d <= spec.latency and score(d) < score(coarse):
                coarse = d
    say(f"dynamic delay {coarse}: ESR {score(coarse):.3e}")

    # 4. At the base rate an oversampled target's aliasing can hide the
    # detector, so re-rank the polished candidates through the oversampler
    # and polish the best there briefly.
    def os_score(pw, a, b):
        # The whole search set: the short set can miss the loud low notes
        # whose level ripple pins the detector down.
        return _solve(_os_rows(search, pw, a, b, coarse, cfg, fs, r, *_range(search, pw, a, b, fs), spec),
                      cfg.input_coefs, cfg.level_coefs, _shape(cfg))[1]

    if time.monotonic() > deadline:
        polished = polished[:1]   # no time to re-rank them all
    ranked = sorted((os_score(p_[1], p_[2], p_[3]), *p_[1:]) for p_ in polished)
    e0, pw, a0, b0 = ranked[0]
    box = [e0, np.log([a0, b0])]
    try:
        optimize.minimize(timed(lambda v: os_score(pw, float(np.exp(v[0])), float(np.exp(v[1]))), box),
                          np.log([a0, b0]), method="Nelder-Mead",
                          options={"maxiter": OS_POLISH_ITER, "xatol": 0.01, "fatol": e0 * 1e-3})
    except _OutOfTime:
        say("dynamic oversampled polish stopped at the time limit")
    if box[0] < e0:
        e0, a0, b0 = float(box[0]), *(float(v) for v in np.exp(box[1]))
    if (pw, a0, b0) != (power, ta, tr):
        power, ta, tr = pw, a0, b0
        lo, hi = _range(data, power, ta, tr, fs)
        say(f"dynamic oversampled polish: power {power}, attack {ta * 1e3:.2f} ms, "
            f"release {tr * 1e3:.2f} ms, ESR {e0:.3e}")
    # The base-rate polish can drift, since that surface cannot match an
    # oversampled target exactly; keep the grid point if it is better here.
    best = next(sc for sc in scores if sc[1] == power)
    grid_esr = os_score(power, best[2], best[3]) if time.monotonic() < deadline else np.inf
    if grid_esr < e0:
        ta, tr = best[2], best[3]
        lo, hi = _range(data, power, ta, tr, fs)
        say(f"dynamic keeps the grid detector: ESR {grid_esr:.3e}")
    esr, coef, unit = _solve_adapted(lambda u: _os_rows(data, power, ta, tr, coarse, cfg, fs, r, lo, hi, spec, u),
                                     cfg, r, lo, hi, say, passes=1, deadline=deadline)
    say(f"dynamic surface: train ESR {esr:.3e}")
    os_model = DynamicCurveModel(fs, power=power, attack_s=ta, release_s=tr, delay=coarse, r=r, level_lo=lo,
                                 level_hi=hi, coef=coef, oversampling=cfg.oversampling, level_unit=unit,
                                 os_filter=cfg.os_filter)
    # A target that does not band-limit its output (no oversampling inside)
    # keeps content between the passband edge and fs / 2 that the
    # oversampled model removes; the base-rate model keeps it. Score both,
    # and at the base rate try the grid detector as well as the polished one.
    shifted = [(x[:len(x) - lat], y[lat:], m[lat:]) for x, y, m in data]
    base_best = None
    tries = [(ta, tr)] + ([(polish_ta, polish_tr), (best[2], best[3])] if time.monotonic() < deadline else [])
    for bta, btr in dict.fromkeys(tries):
        blo, bhi = _range(shifted, power, bta, btr, fs)
        esr1 = _solve(_base_rows(shifted, power, bta, btr, cfg, fs, r, blo, bhi), cfg.input_coefs, cfg.level_coefs, _shape(cfg))[1]
        if base_best is None or esr1 < base_best[0]:
            base_best = (esr1, bta, btr, blo, bhi)
    _, bta, btr, blo, bhi = base_best
    esr1, coef1, unit1 = _solve_adapted(lambda u: _base_rows(shifted, power, bta, btr, cfg, fs, r, blo, bhi, u),
                                        cfg, r, blo, bhi, say, deadline=deadline)
    say(f"dynamic surface at the base rate: train ESR {esr1:.3e} (release {btr * 1e3:.2f} ms)")
    if esr1 < esr:
        return DynamicCurveModel(fs, power=power, attack_s=bta, release_s=btr, delay=0, r=r, level_lo=blo,
                                 level_hi=bhi, coef=coef1, oversampling=1, level_unit=unit1)
    return os_model
