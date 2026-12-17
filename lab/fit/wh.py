"""Fit a parallel Wiener-Hammerstein model.

Alternates three steps on random training chunks:
  * spline coefficients by linear least squares (exact, given the filters);
  * post filters by least squares (exact, given the curves);
  * pre filters by Adam on the analytic gradient through the oversampler.
Scale between the three parts is fixed by normalising each pre filter.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import linalg, signal

from ..models import WHModel
from ..models import dsp
from .data import chunks


@dataclass
class WHConfig:
    branches: int = 1
    coefs: int = 32
    a_taps: int = 64
    b_taps: int = 2048
    fit_seconds: float = 16.0
    chunk_s: float = 1.0
    iterations: int = 30
    seed: int = 0
    oversampling: int = dsp.OVERSAMPLE
    #: oversampler filter (see dsp.make_spec); None is the clean half-band cascade
    os_filter: dict | None = None
    #: weight the loss by 1 / local level so quiet passages are fitted too
    balance: bool = False
    #: "split" tries every allocation of the best linear approximation's poles
    #: and zeros to the pre filter; "hammerstein" starts with an identity pre
    #: filter; "wiener" puts the whole approximation before the curve
    init: str = "split"
    #: constrain every post filter to zero DC gain (the target blocks DC)
    zero_dc: bool = False
    #: stop refining (keeping the best so far) after this many seconds
    time_limit_s: float = float("inf")
    #: move spline knots towards the curve's bends after each linear solve
    adapt_knots: bool = True
    #: odd curves only (f(-u) = -f(u)): no even harmonics, for targets that make none
    symmetric: bool = False


# Curve range relative to the largest value seen in training; beyond it the
# curve continues linearly.
# The curve spans this multiple of the largest training input (inputs beyond
# it hold the end value). Spline coefficients in the tails, beyond the
# outermost ones with WEAK_SUPPORT of the best-supported one's data, are
# smoothed hard, so the curve continues
# straight (a clipper stays flat) where training data is sparse: a loud tone
# at a resonant pre filter's peak drives the curve further than most
# training material does. A wider range costs resolution near zero.
RANGE_HEADROOM = 1.25
WEAK_SUPPORT = 1e-2
CORNER_GAIN = 0.9
# Curve/post-filter alternations once a start is chosen (screening uses 2).
DEEP_ALTERNATIONS = 4


class _Branch:
    def __init__(self, a, coef, r, b, unit=None):
        self.a, self.coef, self.r, self.b, self.unit = a, coef, r, b, unit


def _forward_branch(br: _Branch, x, spec):
    u = dsp.fir(x, br.a)
    U = dsp.up(u, spec)
    curve = dsp.CubicCurve(br.coef, br.r, br.unit)
    V = curve(U)
    v = dsp.down(V, spec)
    return u, U, curve, v, dsp.fir(v, br.b)


def _features(br: _Branch, U, spec, n):
    """Columns: post-filtered, downsampled response of each spline basis function."""
    B = dsp.basis(U, len(br.coef), br.r, br.unit).tocsc()
    cols = np.empty((n, len(br.coef)), np.float64)
    lo, hi = U < -br.r, U > br.r
    for j in range(len(br.coef)):
        phi = B[:, j].toarray().ravel()
        cols[:, j] = dsp.fir(dsp.down(phi, spec), br.b)
    # Linear extrapolation beyond the range follows the edge basis functions;
    # outside data is rare in training, so its slope term is left to the edges.
    del lo, hi
    return cols


def _second_difference(n: int) -> np.ndarray:
    d = np.zeros((n - 2, n))
    for i in range(n - 2):
        d[i, i:i + 3] = [1.0, -2.0, 1.0]
    return d.T @ d


def _greville(n: int, unit) -> np.ndarray:
    """Greville abscissae of the cubic spline basis on the unit range: where
    each coefficient sits along the curve's input."""
    t = dsp.knots(n, 1.0, unit)
    return np.array([t[j + 1:j + 4].mean() for j in range(n)])


def _odd_map(n: int) -> np.ndarray:
    """n x (n // 2) matrix taking free coefficients to an odd curve's
    coefficients (c_j = -c_{n-1-j}, a middle one zero) on symmetric knots."""
    M = np.zeros((n, n // 2))
    for j in range(n // 2):
        M[j, j], M[n - 1 - j, j] = -1.0, 1.0
    return M


def symmetric_unit(unit: np.ndarray | None, n_coef: int) -> np.ndarray:
    """The nearest knot layout that is symmetric about zero."""
    u = dsp.warped_unit_knots(n_coef) if unit is None else np.asarray(unit, np.float64)
    out = 0.5 * (u - u[::-1])
    out[0], out[-1] = -1.0, 1.0
    return out


def _solve_coefs(branches, data, spec, ridge=1e-10, smooth=1e-9, unsupported=1e-2, symmetric=False):
    k = sum(len(b.coef) for b in branches)
    G = np.zeros((k, k))
    g = np.zeros(k)
    for x, y, mask in data:
        cols = []
        for br in branches:
            U = dsp.up(dsp.fir(x, br.a), spec)
            cols.append(_features(br, U, spec, len(x)))
        F = np.concatenate(cols, axis=1) * mask[:, None]
        G += F.T @ F
        g += F.T @ (y * mask)
    # Curvature penalty: strong where the training data gives a coefficient
    # little support, so the curve continues linearly into ranges the data never
    # reaches, and negligible where the data pins the curve down.
    scale = np.trace(G) / k
    support = np.diag(G).copy()
    i = 0
    for br in branches:
        n = len(br.coef)
        sup = support[i:i + n]
        # Unsupported anywhere, or in the sparse tails beyond the outermost
        # coefficients with WEAK_SUPPORT of the peak: interior coefficients
        # (narrow ones packed at a kink) keep the light penalty.
        weak = sup < 1e-4 * sup.max()
        core = np.flatnonzero(sup >= WEAK_SUPPORT * sup.max())
        if len(core):
            weak[:core[0]] = True
            weak[core[-1] + 1:] = True
        # Second differences of slope between Greville points, so a straight
        # line costs nothing however unevenly the knots are spaced (adapted
        # knots crowd the ends; plain coefficient differences there bent the
        # tails over and the linear continuation beyond the range with them).
        # Each row is scaled by its local spacing, so evenly spaced
        # coefficients keep the plain [1, -2, 1] weights.
        at = _greville(n, br.unit)
        for j in range(n - 2):
            w = unsupported if weak[j:j + 3].any() else smooth
            h = 0.5 * (at[j + 2] - at[j])
            a, b = h / (at[j + 1] - at[j]), h / (at[j + 2] - at[j + 1])
            d = np.zeros(n)
            d[j:j + 3] = [a, -(a + b), b]
            G[i:i + n, i:i + n] += w * scale * np.outer(d, d)
        i += n
    G[np.diag_indices(k)] += ridge * scale
    if symmetric:
        M = linalg.block_diag(*[_odd_map(len(br.coef)) for br in branches])
        c = M @ linalg.solve(M.T @ G @ M, M.T @ g, assume_a="pos")
    else:
        c = linalg.solve(G, g, assume_a="pos")
    i = 0
    for br in branches:
        br.coef = c[i:i + len(br.coef)]
        i += len(br.coef)


def _solve_post(branches, data, spec, taps, iterations=80, tol=1e-12, zero_dc=False):
    """Least-squares post filters given the curves, warm started from the
    current filters."""
    vs = [[_forward_branch(br, x, spec)[3] for br in branches] for x, _, _ in data]
    start = [np.pad(br.b[:taps], (0, max(0, taps - len(br.b)))) for br in branches]
    for br, b in zip(branches, _masked_fir_ls(vs, data, start, iterations, tol, zero_dc)):
        br.b = b


def _masked_fir_ls(vs, data, start, iterations=80, tol=1e-12, zero_dc=False):
    """Solve y ~ sum_i fir(v_i, b_i) over the scored samples exactly, by
    conjugate gradients on the normal equations. With zero_dc every b_i is
    held to zero sum (projected CG)."""
    taps = len(start[0])
    nb = len(start)
    project = (lambda bs: [b - b.mean() for b in bs]) if zero_dc else (lambda bs: bs)

    def forward(bs):
        return [sum(dsp.fir(v, b) for v, b in zip(vchunk, bs)) * mask
                for vchunk, (_, _, mask) in zip(vs, data)]

    def adjoint(es):
        out = [np.zeros(taps) for _ in range(nb)]
        for vchunk, e in zip(vs, es):
            for i, v in enumerate(vchunk):
                out[i] += dsp.fir_grad(e, v, taps)
        return out

    def normal(bs):
        return project(adjoint(forward(bs)))

    dot = lambda p, q: float(sum(np.dot(a, b) for a, b in zip(p, q)))
    bs = project([b.copy() for b in start])
    rhs = project(adjoint([y * mask for _, y, mask in data]))
    r = [g - h for g, h in zip(rhs, normal(bs))]
    p = [ri.copy() for ri in r]
    rr = dot(r, r)
    rr0 = dot(rhs, rhs) or 1.0
    for _ in range(iterations):
        if rr / rr0 < tol:
            break
        ap = normal(p)
        alpha = rr / dot(p, ap)
        bs = [b + alpha * pi for b, pi in zip(bs, p)]
        r = [ri - alpha * api for ri, api in zip(r, ap)]
        rr_new = dot(r, r)
        p = [ri + (rr_new / rr) * pi for ri, pi in zip(r, p)]
        rr = rr_new
    return bs


def _loss_and_grad_a(branches, data, spec):
    loss = 0.0
    den = 0.0
    grads = [np.zeros_like(br.a) for br in branches]
    for x, y, mask in data:
        parts = [_forward_branch(br, x, spec) for br in branches]
        pred = sum(p[4] for p in parts)
        e = (pred - y) * mask
        loss += float(np.sum(e ** 2))
        den += float(np.sum((y * mask) ** 2))
        for i, (br, (u, U, curve, v, _)) in enumerate(zip(branches, parts)):
            gv = dsp.fir_adjoint(e, br.b)
            gV = dsp.down_adjoint(gv, spec, len(U))
            gU = gV * curve.derivative(U)
            gu = dsp.up_adjoint(gU, spec)
            grads[i] += dsp.fir_grad(gu, x, len(br.a))
    return loss / den, [2.0 * g / den for g in grads]


def _normalise(br: _Branch):
    gain = np.sum(br.a)
    if abs(gain) < 1e-6:
        gain = np.sqrt(np.sum(br.a ** 2))
    br.a = br.a / gain
    # The spline range follows the pre filter's scale; coefficients are refit next.


def _bla(data, taps):
    """Best linear approximation as an FIR of `taps` taps (exact masked LS)."""
    return _masked_fir_ls([[x] for x, _, _ in data], data, [np.zeros(taps)])[0]


def _iir_fit(h_fir: np.ndarray, fs: float, order: int, iterations: int = 6, delay: int = 0):
    """Rational fit of an FIR's response, 20 Hz to 20 kHz (Steiglitz-McBride
    style reweighting of Levy's linear least squares). `delay` samples of pure
    delay are removed in the frequency domain first, so band-limiting filters
    with pre-ringing are not truncated."""
    f = np.geomspace(20.0, 20_000.0, 400)
    w = np.exp(-2j * np.pi * f / fs)
    H = signal.freqz(h_fir, 1, worN=f, fs=fs)[1] * np.exp(2j * np.pi * f * delay / fs)
    powers = np.vander(w, order + 1, increasing=True)        # 1, z^-1, ...
    weight = np.ones(len(f))
    num = den = None
    for _ in range(iterations):
        # B(z) - H A'(z) z^-1... with a0 = 1: B(w) - H * sum_{k>=1} a_k w^k = H
        cols = np.concatenate([powers, -H[:, None] * powers[:, 1:]], axis=1) * weight[:, None]
        rhs = H * weight
        M = np.concatenate([cols.real, cols.imag])
        v = np.concatenate([rhs.real, rhs.imag])
        sol = np.linalg.lstsq(M, v, rcond=None)[0]
        num = sol[: order + 1]
        den = np.concatenate([[1.0], sol[order + 1:]])
        weight = 1.0 / np.maximum(np.abs(powers @ den), 1e-6)
    return num, den


def _root_groups(roots: np.ndarray) -> list[np.ndarray]:
    """Group roots into real roots and conjugate pairs."""
    groups, used = [], np.zeros(len(roots), bool)
    for i, r in enumerate(roots):
        if used[i]:
            continue
        used[i] = True
        if abs(r.imag) > 1e-9:
            j = int(np.argmin(np.abs(roots - np.conj(r)) + used * 1e9))
            used[j] = True
            groups.append(np.array([r, roots[j]]))
        else:
            groups.append(np.array([r.real]))
    return groups


def split_candidates(bla: np.ndarray, fs: float, taps: int, order: int = 4, limit: int = 16,
                     delay: int = 0) -> list[np.ndarray]:
    """Pre-filter candidates: every allocation of the BLA's pole and zero
    groups to the filter before the curve. Stable poles only."""
    num, den = _iir_fit(bla, fs, order, delay=delay)
    # Coefficients are in powers of z^-1, which is numpy's descending order in z.
    zeros = list(np.roots(num)) if np.any(num) else []
    poles = list(np.roots(den))
    # Drop near pole-zero cancellations: they carry no shape, only gain risk.
    for p_ in list(poles):
        if zeros:
            j = int(np.argmin([abs(p_ - z) for z in zeros]))
            if abs(p_ - zeros[j]) < 0.01:
                poles.remove(p_)
                zeros.pop(j)
    zeros, poles = np.array(zeros, complex), np.array(poles, complex)
    pg = [g for g in _root_groups(poles) if np.all(np.abs(g) < 1.0)]
    zg = _root_groups(zeros)
    groups = [("p", g) for g in pg] + [("z", g) for g in zg]
    imp = np.zeros(taps)
    imp[0] = 1.0
    out = []
    for mask in range(1 << len(groups)):
        p = [g for i, (k, g) in enumerate(groups) if k == "p" and mask >> i & 1]
        z = [g for i, (k, g) in enumerate(groups) if k == "z" and mask >> i & 1]
        b = np.real(np.poly(np.concatenate(z))) if z else np.array([1.0])
        a = np.real(np.poly(np.concatenate(p))) if p else np.array([1.0])
        h = signal.lfilter(b, a, imp)
        if np.all(np.isfinite(h)) and np.max(np.abs(h)) > 0:
            out.append(h)
        if len(out) >= limit:
            break
    return out


REMAINDER_PASS_HZ = (19_000.0, 23_000.0)
REMAINDER_WINDOW = 4096


def _remainder(h: np.ndarray, c: float, fs: int, taps: int, n: int = REMAINDER_WINDOW) -> np.ndarray:
    """The quiet response minus a broadband gain c, faded out above the audio
    band. The target's own band limiting near fs / 2 is in the measured
    response but not in a flat gain, so subtracting c there would leave a
    large spurious high band in the second path."""
    H = np.fft.rfft(h[:n], n) - c
    f = np.fft.rfftfreq(n, 1.0 / fs)
    lo, hi = REMAINDER_PASS_HZ
    fade = np.clip((hi - f) / (hi - lo), 0.0, 1.0)
    H *= 0.5 - 0.5 * np.cos(np.pi * fade)
    return np.fft.irfft(H, n)[:taps]


def _rational_remainder(h: np.ndarray, c: float, fs: int, taps: int, order: int):
    """Impulse response of a stable rational fit to the quiet response minus
    the broadband gain c, or None when the fit is unstable."""
    rest = np.asarray(h[:REMAINDER_WINDOW], float).copy()
    rest[0] -= c
    num, den = _iir_fit(rest, fs, order)
    if not np.all(np.abs(np.roots(den)) < 0.9999):
        return None
    imp = np.zeros(taps)
    imp[0] = 1.0
    out = signal.lfilter(num, den, imp)
    return out if np.all(np.isfinite(out)) else None


def fit_wh(train_pairs, sample_rate: int, cfg: WHConfig, progress=None, linear_ir=None,
           start: WHModel | None = None) -> WHModel:
    """linear_ir: optional (impulse response, delay) of the target measured at
    a quiet level. Its poles and zeros seed the pre/post split far better than
    a best linear approximation taken from loud, coloured training material.
    With `start`, continue from that model's parts (same shape) instead of
    searching starting points: used when the training data only grew."""
    from scipy.optimize import minimize

    t_start = time.monotonic()
    say = progress or (lambda msg: None)
    spec = dsp.make_spec(sample_rate, cfg.oversampling, cfg.os_filter)
    context = cfg.a_taps + cfg.b_taps + 4 * spec.latency
    # Rank by RMS as well as peak: sustained loud tones are what drive a
    # resonant pre filter to the curve's full range.
    data = chunks(train_pairs, cfg.fit_seconds, cfg.chunk_s, context, sample_rate, cfg.seed, cfg.balance,
                  rank="rms")
    rng = np.random.default_rng(cfg.seed)

    def set_ranges(branches):
        for br in branches:
            peak = max(float(np.max(np.abs(dsp.up(dsp.fir(x, br.a), spec)))) for x, _, _ in data)
            br.r = RANGE_HEADROOM * peak

    def solve_linear_parts(branches, alternations=2):
        # Curve and post filter are bilinear: alternate exact solves. Each
        # round cuts the error several-fold until the pre filter limits it.
        for br in branches:
            _normalise(br)
            if cfg.symmetric:
                br.unit = symmetric_unit(br.unit, len(br.coef))
        set_ranges(branches)
        _solve_coefs(branches, data, spec, symmetric=cfg.symmetric)
        for _ in range(alternations):
            _solve_post(branches, data, spec, cfg.b_taps, zero_dc=cfg.zero_dc)
            _solve_coefs(branches, data, spec, symmetric=cfg.symmetric)
        if cfg.zero_dc:
            # Zero-DC post filters make a constant curve offset unobservable;
            # pin curve(0) = 0 so the clone does not start with a DC step.
            for br in branches:
                br.coef = br.coef - float(dsp.CubicCurve(br.coef, br.r, br.unit)(np.zeros(1))[0])

    def fresh(pres):
        brs = []
        for i in range(cfg.branches):
            a = np.zeros(cfg.a_taps)
            if i < len(pres):
                a[:min(len(pres[i]), cfg.a_taps)] = pres[i][:cfg.a_taps]
            else:
                a[0] = 1.0
                a[1:] = 0.3 * rng.standard_normal(cfg.a_taps - 1) / np.sqrt(cfg.a_taps)
            b = np.zeros(cfg.b_taps)
            b[0] = 1.0
            brs.append(_Branch(a, np.zeros(cfg.coefs), 1.0, b))
        return brs

    # Start: try every allocation of the best linear approximation's poles and
    # zeros to the pre filter, keep the best after one linear solve.
    # The oversampler's delay sits between the two filters; remove it so the
    # rational fit sees only the filters.
    bla_full = _bla(data, cfg.b_taps)
    bla = bla_full[spec.latency:]
    if cfg.init != "split":
        candidates = []
    elif linear_ir is not None:
        candidates = split_candidates(np.asarray(linear_ir[0], float), sample_rate, cfg.a_taps,
                                      delay=int(linear_ir[1]))
    else:
        candidates = split_candidates(bla_full, sample_rate, cfg.a_taps, delay=spec.latency)
    if cfg.init == "wiener":
        if linear_ir is not None:
            h, d = np.asarray(linear_ir[0], float), int(linear_ir[1])
            candidates = [h[d:d + cfg.a_taps]]
        else:
            candidates = [bla[:cfg.a_taps]]
    identity = np.r_[1.0, np.zeros(cfg.a_taps - 1)]
    candidates = candidates or [identity]
    if cfg.branches >= 2 and cfg.init == "split":
        # Parallel paths: one branch straight through, the other taking each
        # allocation of the quiet response's poles and zeros in turn.
        starts = [[identity, c] for c in candidates[1:]] or [[identity]]
        if linear_ir is not None:
            # Also split the quiet response into a broadband part and a
            # remainder: subtract the gain at DC or at Nyquist, which leaves
            # a band-pass or a low-pass shaped second path.
            h, d = np.asarray(linear_ir[0], float), int(linear_ir[1])
            hd = h[d:d + cfg.a_taps].copy()
            # Gains over the same window the remainder is formed from: the
            # whole measured response also sums its pre-ringing and far tail,
            # which would leave a broadband residue in the second path.
            hw = h[d:d + REMAINDER_WINDOW]
            for c in (float(np.sum(hw)), float(np.sum(hw * (-1.0) ** np.arange(len(hw))))):
                rest = _remainder(h[d:], c, sample_rate, cfg.a_taps)
                if np.max(np.abs(rest)) > 1e-3 * np.max(np.abs(hd)):
                    starts.append([identity, rest])
                    # Low-order rational fits of the remainder: effect filters
                    # are low order, and the fit removes the truncation and
                    # band-edge ripple the faded remainder keeps.
                    for order in (2, 4):
                        smooth = _rational_remainder(h[d:], c, sample_rate, cfg.a_taps, order)
                        if smooth is not None:
                            starts.append([identity, smooth])
    else:
        starts = [[c] for c in candidates]
    best_start = None
    if start is not None:
        branches = [_Branch(br["a"].copy(), br["coef"].copy(), br["r"], br["b"].copy(),
                            None if br["knots"] is None else br["knots"].copy()) for br in start.branches]
        _solve_coefs(branches, data, spec, symmetric=cfg.symmetric)
        loss = _loss_and_grad_a(branches, data, spec)[0]
        say(f"wh warm start: train ESR {loss:.3e}")
        best_start = (loss, branches)
        starts = []
    over = lambda: time.monotonic() - t_start > cfg.time_limit_s
    for i, pres in enumerate(starts):
        if best_start is not None and over():
            say(f"wh time limit reached after {i}/{len(starts)} starts")
            break
        brs = fresh(pres)
        solve_linear_parts(brs)
        loss = _loss_and_grad_a(brs, data, spec)[0]
        say(f"wh start {i + 1}/{len(starts)}: train ESR {loss:.3e}")
        if best_start is None or loss < best_start[0]:
            best_start = (loss, brs)
    branches = best_start[1]
    sizes = [len(br.a) for br in branches]

    def objective(theta):
        i = 0
        for br, n in zip(branches, sizes):
            br.a = theta[i:i + n]
            i += n
        loss, grads = _loss_and_grad_a(branches, data, spec)
        return loss, np.concatenate(grads)

    def adapt(brs):
        for br in brs:
            br.unit = dsp.adapt_unit_knots(dsp.CubicCurve(br.coef, br.r, br.unit))
        solve_linear_parts(brs, DEEP_ALTERNATIONS)
        return _loss_and_grad_a(brs, data, spec)[0]

    if cfg.adapt_knots and start is None:
        for k in range(2):
            if over():
                say("wh time limit reached before knot adaptation")
                break
            loss = adapt(branches)
            say(f"wh knots {k + 1}/2: train ESR {loss:.3e}")
            best_start = (loss, branches)

    snapshot = lambda: [(br.a.copy(), br.coef.copy(), br.r, br.b.copy(),
                         None if br.unit is None else br.unit.copy()) for br in branches]
    best = (best_start[0], snapshot())
    outer = max(1, cfg.iterations // 5)
    for it in range(1, outer + 1):
        if time.monotonic() - t_start > cfg.time_limit_s:
            say(f"wh time limit reached after {it - 1}/{outer} iterations")
            break
        theta0 = np.concatenate([br.a for br in branches])
        res = minimize(objective, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 5})
        objective(res.x)
        if cfg.adapt_knots:
            loss = adapt(branches)
        else:
            solve_linear_parts(branches, DEEP_ALTERNATIONS)
            loss = _loss_and_grad_a(branches, data, spec)[0]
        say(f"wh iteration {it}/{outer}: train ESR {loss:.3e}")
        if loss < best[0]:
            best = (loss, snapshot())
    if cfg.adapt_knots and start is None:   # a warm start keeps the corners it was fitted with
        best = _try_corners(best, branches, data, spec, solve_linear_parts, say, over)
    params = [{"a": a, "coef": c, "r": r, "b": b, "knots": u} for a, c, r, b, u in best[1]]
    return WHModel(sample_rate, params, cfg.oversampling, cfg.os_filter)


def _try_corners(best, branches, data, spec, solve_linear_parts, say, over=lambda: False):
    """Per branch, gather knots into sharp corners where the curve bends most
    (a hard clipper's knees), nudged by a fraction of the local knot gap;
    keep a change only if the training loss improves clearly: on a smooth
    curve a corner barely changes the loss but can add ripple at low level."""
    def restore(snap):
        for br, (a, c, r, b, u) in zip(branches, snap):
            br.a, br.coef, br.r, br.b, br.unit = a.copy(), c.copy(), r, b.copy(), None if u is None else u.copy()

    for i in range(len(branches)):
        restore(best[1])
        br = branches[i]
        unit = br.unit if br.unit is not None else dsp.warped_unit_knots(len(br.coef))
        corners = dsp.find_corners(dsp.CubicCurve(br.coef, br.r, br.unit))
        if not corners:
            continue
        gaps = [float(np.min(np.abs(unit[1:-1] - w)) + 1e-4) for w in corners]
        for shift in (0.0, -0.5, 0.5):
            if over():
                say("wh time limit reached during corner trials")
                restore(best[1])
                return best
            trial = dsp.corner_unit_knots(unit, [w + shift * g for w, g in zip(corners, gaps)])
            if trial is None:
                continue
            restore(best[1])
            branches[i].unit = trial
            solve_linear_parts(branches, DEEP_ALTERNATIONS)
            loss = _loss_and_grad_a(branches, data, spec)[0]
            say(f"wh corners, branch {i + 1}, shift {shift:+.1f}: train ESR {loss:.3e}")
            if loss < CORNER_GAIN * best[0]:
                best = (loss, [(b.a.copy(), b.coef.copy(), b.r, b.b.copy(),
                                None if b.unit is None else b.unit.copy()) for b in branches])
    restore(best[1])
    return best
