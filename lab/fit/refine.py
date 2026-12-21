"""Refinement loop: choose a family from the behaviour profile and grow the
model round by round until the dev split meets the threshold, progress
stalls, or the compute budget runs out."""
from __future__ import annotations

import time

import numpy as np
from dataclasses import dataclass, field, replace

from ..capture import Capture
from ..dataset import DatasetView
from ..models.dsp import OVERSAMPLE, make_spec
from ..validate import grades
from ..validate.thresholds import CLONE, VERDICT
from . import checkpoint
from . import aliasing
from . import recurrent as rec
from .data import aligned_pairs, dev_esr
from .post import fixed_filter, prepare_pairs, split
from .linear import fit_fir, taps_for
from .dynamic import DynConfig, fit_dynamic
from .lookahead import LookaheadConfig, fit_lookahead
from .wh import WHConfig, fit_wh


# Dev ESR must beat the threshold by this factor before refinement stops,
# because test material comes from other generators.
MARGIN = 0.25
# Wiener-Hammerstein rounds are cheap enough to keep going until the
# structure is essentially exact: the ESR threshold alone is loose enough
# that a one-branch model can meet it while missing a second branch.
STRUCTURE_ESR = 1e-5
# Level-dependent curve rounds after the first reuse its detector and cost
# minutes, and a dev ESR near 1e-5 still leaves loud harmonics a few dB out.
DYNAMIC_STRUCTURE_ESR = 1e-6
# A round is not started with less than this much budget left.
MIN_ROUND_S = 60.0
#: A round with no earlier round of its family to time it needs at least this
#: much left (or this share of the budget, if less): a curve fit's last
#: solves and the dev scoring run past its own time limit (a round started
#: with 100 s left took 264 s on a real limiter).
UNTIMED_MIN_S = 300.0
UNTIMED_MIN_SHARE = 0.1
#: What a recurrent round leaves for the curve rounds after it: their last
#: times (this much for one not yet timed), at most LATER_SHARE of the
#: budget. A stateful saturator's exact fit came from a late curve round.
UNTIMED_RESERVE_S = 450.0
LATER_SHARE = 0.25
# The share of the fit budget the recurrent rounds may use together. The
# recurrent family won most real level-dependent targets when it had time;
# the curve families keep the rest.
RECURRENT_SHARE = 0.8


@dataclass
class FitResult:
    model: object
    family: str
    history: list[float] = field(default_factory=list)
    budget_exhausted: bool = False
    #: every family in the schedule stopped improving before the threshold
    stalled: bool = False
    stop_reason: str = ""
    seconds: float = 0.0
    #: the oversampler chosen to copy the target's aliasing
    authentic: dict | None = None


def blocks_dc(measurement, even_floor: float = 1e-3, ratio: float = 0.01) -> bool:
    """True when the target makes clear even-order distortion but no matching
    DC: a memoryless curve that makes a second harmonic also makes DC of the
    same order, so near-zero DC means a DC blocker after the curve."""
    evidence = []
    for a in measurement.tones.values():
        h = np.asarray(a["harmonics"])
        if len(h) < 2 or not np.isfinite(h[1]) or abs(h[0]) == 0:
            continue
        if abs(h[1]) > even_floor * abs(h[0]):
            evidence.append(abs(a["dc"]) / abs(h[1]))
    return bool(evidence) and max(evidence) < ratio


def makes_dc(measurement, limit: float = CLONE["dc_fs"]) -> bool:
    """True when any stepped sine leaves the target with a DC offset beyond
    the clone limit: an asymmetric curve makes real DC, which a recurrent
    clone's DC blocker would remove."""
    return any(abs(float(a["dc"])) > limit for a in measurement.tones.values())


def makes_no_even_harmonics(measurement, floor: float = 1e-4) -> bool:
    """True when no tone shows a second or fourth harmonic above -80 dBc."""
    worst = 0.0
    for a in measurement.tones.values():
        h = np.asarray(a["harmonics"])
        if len(h) < 4 or abs(h[0]) == 0:
            continue
        even = [abs(v) for v in (h[1], h[3]) if np.isfinite(v)]
        if even:
            worst = max(worst, max(even) / abs(h[0]))
    return bool(measurement.tones) and bool(worst < floor)


def quiet_ir(measurement):
    """Impulse response from the quietest sweep, with the target's latency."""
    if not measurement.sweeps:
        return None
    return measurement.sweeps[min(measurement.sweeps)], measurement.latency


def schedule(profile: dict, fs: int, quick: bool = False, zero_dc: bool = False, symmetric: bool = False):
    """Rounds of increasing capacity, as (family, config) pairs, for what the
    profile calls for."""
    if profile["linear"]:
        base = taps_for(profile["memory_seconds"], fs)
        return [("fir", {"taps": t}) for t in (base, min(base * 2, 1 << 15), min(base * 4, 1 << 15))]
    static = _static_rounds(profile, fs, quick, zero_dc, symmetric)
    borderline = bool(profile.get("memory_borderline"))
    if profile["memory"] == "long":
        # Near the long-memory line a static model may still be the right
        # one (an analogue EQ whose history difference reads -34 dB): two
        # static rounds first, since they are quick to rule out.
        return (static[:2] if borderline else []) + _long_rounds(profile, quick, symmetric)
    if borderline:
        return static + _long_rounds(profile, quick, symmetric)
    return static


def _long_rounds(profile: dict, quick: bool, symmetric: bool) -> list:
    """Rounds for a level-dependent target: one lookahead gain round when the
    gain leads its cause, then the first level-dependent curve round (cheap,
    and a plain compressor meets its goal there), then the recurrent model,
    which fits best on most real targets but needs most of the budget, then
    the remaining rounds."""
    secs = 6.0 if quick else 16.0
    # The second level-dependent round keeps the first round's detector
    # and tries a gain that depends on level only (a compressor): fewer
    # unknowns, no ripple along the input.
    dyn = [("dynamic_curve", DynConfig(input_coefs=24, level_coefs=16, fit_seconds=secs, symmetric=symmetric)),
           ("dynamic_curve", DynConfig(input_coefs=8, level_coefs=24, fit_seconds=secs, seed=1, gain_only=True)),
           ("dynamic_curve", DynConfig(input_coefs=32, level_coefs=24, fit_seconds=secs, seed=2,
                                       symmetric=symmetric))]
    look = []
    lead = int(profile.get("lookahead_samples", 0))
    if lead > 0:
        # Gain moves before its cause: a model that sees the input ahead of
        # the audio it scales can follow that.
        look = [("lookahead_gain", LookaheadConfig(level_coefs=24, fit_seconds=secs, lookahead_hint=lead,
                                                   max_lookahead=max(512, 2 * lead))),
                ("lookahead_gain", LookaheadConfig(level_coefs=32, fit_seconds=secs, seed=1,
                                                   lookahead_hint=lead, max_lookahead=max(512, 2 * lead)))]
    neural = []
    if rec.available():
        # It gets RECURRENT_SHARE of the budget, bounded by time rather than
        # steps (the step count is a ceiling). A full fit spends it on one
        # round: a second, larger model starting from scratch did worse in
        # the same time than the first one trained for longer.
        if quick:
            neural = [("recurrent", rec.RNNConfig(hidden=24, steps=300, lr=2e-3, seed=1)),
                      ("recurrent", rec.RNNConfig(hidden=32, steps=600, lr=1e-3, seed=2))]
        else:
            neural = [("recurrent", rec.RNNConfig(hidden=24, steps=100000, lr=2e-3, seed=1))]
    # A measured lookahead puts lookahead gain first: it is the one family
    # that can move gain ahead of its cause, and a curve round that comes
    # near the threshold would otherwise end the fit before it ran.
    return look[:1] + dyn[:1] + neural + look[1:] + dyn[1:]


def _static_rounds(profile: dict, fs: int, quick: bool, zero_dc: bool, symmetric: bool) -> list:
    b = min(taps_for(profile["memory_seconds"], fs, minimum=1024), 4096)
    secs, iters = (8.0, 10) if quick else (16.0, 30)
    rounds = [
        WHConfig(branches=1, coefs=48, a_taps=128, b_taps=b, fit_seconds=secs, iterations=iters),
        # 128 pre taps: a resonant pre filter (a band-pass before a clipper)
        # rings for longer than 64 samples, and the curve magnifies the
        # truncation at loud levels.
        WHConfig(branches=2, coefs=48, a_taps=128, b_taps=min(b, 2048), fit_seconds=secs, iterations=iters,
                 seed=2),
        WHConfig(branches=1, coefs=48, a_taps=64, b_taps=b, fit_seconds=secs, iterations=iters, init="wiener"),
        WHConfig(branches=2, coefs=64, a_taps=128, b_taps=min(b, 2048), fit_seconds=2 * secs,
                 iterations=2 * iters, seed=3, init="wiener"),
    ]
    return [("wiener_hammerstein", replace(r, zero_dc=zero_dc, symmetric=symmetric)) for r in rounds]


def _latency(family: str, cfg, fs: int) -> int:
    if family in ("wiener_hammerstein", "dynamic_curve"):
        return make_spec(fs, cfg.oversampling, cfg.os_filter).latency
    return 0


VARIANT_FAMILIES = ("wiener_hammerstein", "dynamic_curve")


def _refit_authentic(rounds: list, authentic: dict) -> None:
    """When the target's aliasing calls for another oversampler, refit the
    round that chose it through that oversampler, and run every later
    round of the same families through it too (in place)."""
    if (authentic["oversampling"], authentic["os_filter"]) == (OVERSAMPLE, None):
        return
    at = authentic["after_round"]
    if len(rounds) > at and rounds[at][1] is not None and getattr(rounds[at][1], "_authentic", False):
        return                                           # already rebuilt (resume)

    def swap(family, cfg):
        if family not in VARIANT_FAMILIES:
            return family, cfg
        new = replace(cfg, oversampling=authentic["oversampling"], os_filter=authentic["os_filter"])
        object.__setattr__(new, "_authentic", True)
        return family, new

    rounds[at:] = [swap(*rounds[at - 1])] + [swap(f, c) for f, c in rounds[at:]]


def _warm_rounds(rounds: list, start) -> list:
    """One round that continues from `start`: the last scheduled config of
    its family, shaped like it and through its oversampler."""
    family = start.family
    cfgs = [c for f, c in rounds if f == family]
    if not cfgs:
        raise ValueError(f"no {family} round in the schedule to continue")
    cfg = cfgs[-1]
    if family == "wiener_hammerstein":
        br = start.branches[0]
        cfg = replace(cfg, branches=len(start.branches), coefs=len(br["coef"]), a_taps=len(br["a"]),
                      b_taps=len(br["b"]), oversampling=start.oversampling, os_filter=start.os_filter)
    elif family == "dynamic_curve":
        cfg = replace(cfg, oversampling=start.oversampling, os_filter=start.os_filter)
    elif family == "recurrent":
        cfg = replace(cfg, hidden=start.hidden)
    return [(family, cfg)]


def _trial_filters(model, factor, chosen, split_pairs, fs, cfg, say):
    """Alias levels depend on the fitted parts as well as the filter, and a
    model fitted through the clean cascade has already absorbed the target
    filter's passband droop, so the fold comparison alone cannot tell close
    filters apart. Short warm-started fits through each filter at the chosen
    factor (taps per phase first, then stopband) pick the one that fits the
    dev split best."""
    trial = replace(cfg, iterations=5, fit_seconds=min(cfg.fit_seconds, 4.0), time_limit_s=120.0)

    def score(filt):
        v = model.variant(factor, filt)
        m = fit_wh(split_pairs(v.latency)[0], fs, replace(trial, oversampling=factor, os_filter=filt), start=v)
        e = dev_esr(m, split_pairs(m.latency)[1])
        say(f"aliasing trial: {factor}x {aliasing.describe(filt)} dev ESR {e:.3e}")
        return e

    tried = {}

    def best_of(filts):
        for f in filts:
            key = (f["taps_per_phase"], f["stop_db"])
            if key not in tried:
                tried[key] = (score(f), f)
        return min((tried[(f["taps_per_phase"], f["stop_db"])] for f in filts), key=lambda c: c[0])[1]

    kaiser = lambda tpp, stop: {"kind": "kaiser", "taps_per_phase": tpp, "stop_db": stop}
    tpp = best_of([kaiser(t, chosen["stop_db"]) for t in aliasing.TAPS_PER_PHASE])["taps_per_phase"]
    best = best_of([kaiser(tpp, s) for s in aliasing.STOP_DB])
    if best != chosen:
        say(f"aliasing trial picks {factor}x {aliasing.describe(best)}")
    return best


def refine(capture: Capture, budget_s: float = 7200.0, quick: bool = False, progress=None,
           resume: bool = True, grade: str | None = None, start=None) -> FitResult:
    """With `grade`, keep refining past the pass threshold until the dev ESR
    meets that fidelity grade's limit (with margin) or the budget runs out.
    With `start` (a fitted model), run one round that continues from it and
    keeps its oversampler: adaptive probe rounds, where only the training
    data grew."""
    say = progress or (lambda m: None)
    prof = capture.record["profile"]
    fs = capture.record["render"]["sample_rate_hz"]
    view = DatasetView(capture.record["splits"], "fit")
    target = CLONE["esr"]["linear" if prof["linear"] else "nonlinear"]
    if grade:
        target = min(target, grades.limit(grade, prof.get("repeatability_floor_db")))
        say(f"aiming for the {grade} grade: dev ESR {MARGIN * target:.1e}")
    rounds = schedule(prof, fs, quick, zero_dc=blocks_dc(capture.measurement),
                      symmetric=makes_no_even_harmonics(capture.measurement))
    if start is not None:
        rounds = _warm_rounds(rounds, start)
    pairs = {}

    def split_pairs(latency):
        if latency not in pairs:
            pairs[latency] = (aligned_pairs(view, "train", latency), aligned_pairs(view, "dev", latency))
        return pairs[latency]

    # A fixed output filter for level-dependent rounds when the target
    # colours even quiet signal (lab.fit.post).
    target_dc = makes_dc(capture.measurement)
    post = fixed_filter(capture.measurement) if any(f == "dynamic_curve" for f, _ in rounds) else None
    pre = None
    if post is not None:
        pre, post = split(post, fs)
        say(f"fixed input and output filters from the quiet response ({len(post)} taps each)")
    post_pairs: dict = {}
    t0 = time.monotonic()
    best = None
    history: list[float] = []
    round_times: list[float] = []
    result = FitResult(None, rounds[0][0])
    key = f"fit_{capture.record['id']}"
    done = 0
    state = checkpoint.load(key) if resume else None
    if state:
        from ..package import load_package
        best = (state["best_score"], load_package(state["best_model"])[1])
        result.stalled = bool(state.get("stalled", False))
        history, round_times, done = state["history"], state["round_times"], state["done"]
        t0 -= state["elapsed"]
        say(f"resuming after round {done} (best dev ESR {best[0]:.3e})")

    def keep(i, finished=False):
        from ..package import save_package
        manifest = save_package(best[1], capture=capture.record, config_extra={"checkpoint": key})
        checkpoint.save(key, {"best_score": best[0], "best_model": manifest["id"], "history": history,
                              "round_times": round_times, "done": i, "elapsed": time.monotonic() - t0,
                              "finished": finished, "stop_reason": result.stop_reason,
                              "budget_exhausted": result.budget_exhausted, "stalled": result.stalled,
                              "skip_family": skip_family, "stall_from": stall_from, "authentic": authentic,
                              "recurrent_s": recurrent_s, "family_times": family_times,
                              "before_recurrent_s": before_recurrent_s})

    authentic = state.get("authentic") if state else None
    if start is not None and aliasing.supports_variants(start):
        authentic = {"oversampling": start.oversampling, "os_filter": start.os_filter, "mismatch_db": None,
                     "after_round": 0, "kept_from": "start"}
    elif authentic:
        _refit_authentic(rounds, authentic)
    skip_family = state.get("skip_family") if state else None
    recurrent_s = float(state.get("recurrent_s", 0.0)) if state else 0.0
    family_times: dict = dict(state.get("family_times", {})) if state else {}
    before_recurrent_s = float(state.get("before_recurrent_s", 0.0)) if state else 0.0
    budget_skipped = False
    stall_from = int(state.get("stall_from", 0)) if state else 0
    for i, (family, cfg) in enumerate(rounds, 1):
        if state and state.get("finished"):
            result.stop_reason, result.budget_exhausted = state["stop_reason"], state["budget_exhausted"]
            result.stalled = bool(state.get("stalled", False))
            break
        if i <= done:
            continue
        if family == skip_family:
            continue
        if best is not None and family != best[1].family and best[0] <= MARGIN * target:
            # A fallback family is only worth its cost when the current one
            # misses the threshold.
            result.stop_reason = "dev ESR meets the threshold with margin"
            break
        if (family == "wiener_hammerstein" and best is not None and best[1].family == family
                and cfg.branches < len(best[1].branches)):
            # A parallel structure already fits better; fewer branches cannot.
            continue
        elapsed = time.monotonic() - t0
        left = budget_s - elapsed
        expect = family_times.get(family)
        if best is not None and left < MIN_ROUND_S:
            result.stop_reason = "compute budget used"
            result.budget_exhausted = best[0] > target
            break
        if best is not None and expect is not None and elapsed + expect > budget_s:
            # This family's last round would overrun what is left. Only a
            # round of the same family predicts that: a later round of
            # another family still starts, with what is left as its limit.
            say(f"round {i}: {family} skipped (its last round took {expect:.0f} s, {left:.0f} s left)")
            budget_skipped = True
            continue
        if (best is not None and expect is None and family != "recurrent"
                and left < min(UNTIMED_MIN_S, UNTIMED_MIN_SHARE * budget_s)):
            say(f"round {i}: {family} skipped (no earlier round to time it, {left:.0f} s left)")
            budget_skipped = True
            continue
        cap = left * 0.8
        # Static rounds (quick to rule out a near-static target) do not count
        # against what the recurrent share leaves: on a stateful saturator
        # they used it all and its curve round never ran.
        ahead = family in ("dynamic_curve", "lookahead_gain") and skip_family != "recurrent" and any(
            f == "recurrent" for f, _ in rounds[i:])
        if ahead:
            # Rounds that run before the recurrent one share what the
            # recurrent share leaves: a slow first curve round on a real
            # compressor otherwise halved the recurrent model's training.
            room = budget_s * (1.0 - RECURRENT_SHARE) - before_recurrent_s
            if room < MIN_ROUND_S and best is not None:
                say(f"round {i}: {family} skipped to leave the recurrent round its time")
                continue
            cap = min(cap, max(MIN_ROUND_S, room))
        round_start = time.monotonic()
        say(f"round {i}: {family} {cfg}")
        train, dev = split_pairs(_latency(family, cfg, fs))
        if family == "fir":
            model = fit_fir(train, cfg["taps"], fs)
        elif family == "recurrent":
            prev = best[1] if best and best[1].family == "recurrent" and best[1].hidden == cfg.hidden else start
            share = budget_s * RECURRENT_SHARE - recurrent_s
            later = sum(1 for f, _ in rounds[i:] if f == "recurrent" and f != skip_family)
            # Recurrent training stops on time, so it may use nearly all
            # that is left.
            limit = min(left * 0.95, share / (later + 1))
            later_s = sum(family_times.get(f, UNTIMED_RESERVE_S) for f, _ in rounds[i:]
                          if f not in ("recurrent", skip_family))
            limit = min(limit, left - min(later_s, LATER_SHARE * budget_s))
            if limit < MIN_ROUND_S and best is not None:
                continue
            if target_dc and cfg.dc_block_hz > 0:
                cfg = replace(cfg, dc_block_hz=0.0)    # the target makes DC: keep it
            model = rec.fit_recurrent(train, fs, replace(cfg, time_limit_s=max(1.0, limit)),
                                      init=prev, progress=say)
        elif family == "lookahead_gain":
            prev = best[1] if best and best[1].family == "lookahead_gain" else start
            model = fit_lookahead(train, fs, replace(cfg, time_limit_s=max(1.0, cap)), progress=say,
                                  start=prev)
        elif family == "dynamic_curve":
            prev = best[1] if best and best[1].family == "dynamic_curve" else start
            if prev is not None and prev.os_filter is not None and start is None:
                # An authentic variant: start from the parts as fitted.
                prev = getattr(prev, "clean", None) or prev.variant(cfg.oversampling, None)
            if post is not None:
                if family not in post_pairs:
                    post_pairs[family] = {}
                key_ = id(train)
                if key_ not in post_pairs[family]:
                    post_pairs[family][key_] = prepare_pairs(train, pre, post)
                train = post_pairs[family][key_]
            model = fit_dynamic(train, fs, replace(cfg, time_limit_s=max(1.0, cap)), progress=say,
                                start=prev)
            if post is not None:
                model = model.with_filters(pre, post)
        else:
            model = fit_wh(train, fs, replace(cfg, time_limit_s=max(1.0, cap)), progress=say,
                           linear_ir=quiet_ir(capture.measurement), start=start)
        if model.latency != _latency(family, cfg, fs):
            dev = split_pairs(model.latency)[1]      # the fit chose another rate
        score = dev_esr(model, dev)
        if aliasing.supports_variants(model):
            # Authentic aliasing: play the fitted parts through the
            # oversampler that folds harmonics back as the target does, and
            # keep that when it fits the dev split better too.
            if authentic is None:
                factor, filt, miss = aliasing.choose(model, capture.measurement, say)
                if family == "wiener_hammerstein" and filt is not None and filt.get("kind") == "kaiser":
                    filt = _trial_filters(model, factor, filt, split_pairs, fs, cfg, say)
                authentic = {"oversampling": factor, "os_filter": filt, "mismatch_db": miss, "after_round": i}
                say(f"authentic aliasing: {factor}x {aliasing.describe(filt)} ({miss:.2f} dB from the target)")
                _refit_authentic(rounds, authentic)
            if (authentic["oversampling"], authentic["os_filter"]) != (model.oversampling, model.os_filter):
                variant = model.variant(authentic["oversampling"], authentic["os_filter"])
                v_score = dev_esr(variant, split_pairs(variant.latency)[1])
                say(f"round {i}: authentic oversampler dev ESR {v_score:.3e}")
                if v_score < score:
                    variant.clean = model       # later rounds start from the fitted parts
                    model, score = variant, v_score
        round_times.append(time.monotonic() - round_start)
        family_times[family] = round_times[-1]
        if ahead:
            before_recurrent_s += round_times[-1]
        if family == "recurrent":
            recurrent_s += round_times[-1]
        if not np.isfinite(score):
            # A diverged fit is a failed round, never the best one.
            say(f"round {i}: dev ESR is not finite; round discarded")
            continue
        say(f"round {i}: dev ESR {score:.3e}")
        if best is None or score < best[0]:
            best = (score, model)
        history.append(best[0])
        if resume:
            keep(i)
        structure = {"wiener_hammerstein": STRUCTURE_ESR, "dynamic_curve": DYNAMIC_STRUCTURE_ESR,
                     "lookahead_gain": DYNAMIC_STRUCTURE_ESR}
        goal = (min(MARGIN * target, structure[family]) if family in structure
                else MARGIN * target)
        if best[0] <= goal:
            result.stop_reason = "dev ESR meets the threshold with margin"
            break
        window = history[stall_from:]
        if len(window) > VERDICT["stall_rounds"]:
            old = window[-1 - VERDICT["stall_rounds"]]
            if (old - window[-1]) / old < VERDICT["stall_improvement"]:
                if any(f != family for f, _ in rounds[i:]):
                    # Another family is scheduled: try it before giving up,
                    # and judge its progress on its own rounds.
                    say(f"{family} stalled; trying the next family")
                    skip_family = family
                    stall_from = len(history) - 1
                    continue
                result.stop_reason = "dev ESR stalled"
                result.stalled = True
                break
        if time.monotonic() - t0 > budget_s:
            result.stop_reason = "compute budget used"
            result.budget_exhausted = True
            break
    else:
        if budget_skipped and not result.stop_reason:
            result.stop_reason = "compute budget used"
            result.budget_exhausted = best is not None and best[0] > target
        result.stop_reason = result.stop_reason or "all refinement rounds used"
        # Every scheduled round ran and the threshold is still missed: the
        # families tried do not get there (as a stall), not a time limit.
        result.stalled = not budget_skipped and best is not None and best[0] > target
    if best is None:
        raise RuntimeError("no refinement round produced a model with a finite dev ESR")
    if resume and not (state and state.get("finished")):
        keep(len(rounds), finished=True)
    result.model = best[1]
    result.authentic = authentic
    result.family = best[1].family
    result.history = history
    result.seconds = time.monotonic() - t0
    return result
