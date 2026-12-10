"""Refinement loop: choose a family from the behaviour profile and grow the
model round by round until the dev split meets the threshold, progress
stalls, or the compute budget runs out."""
from __future__ import annotations

import time

import numpy as np
from dataclasses import dataclass, field, replace

from ..capture import Capture
from ..dataset import DatasetView
from ..models.dsp import OversamplerSpec
from ..validate.thresholds import CLONE, VERDICT
from . import checkpoint
from . import recurrent as rec
from .data import aligned_pairs, dev_esr
from .linear import fit_fir, taps_for
from .bias import BiasConfig, fit_bias
from .dynamic import DynConfig, fit_dynamic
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


@dataclass
class FitResult:
    model: object
    family: str
    history: list[float] = field(default_factory=list)
    budget_exhausted: bool = False
    stop_reason: str = ""
    seconds: float = 0.0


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
    if profile["memory"] == "long":
        secs = 6.0 if quick else 16.0
        # The second round keeps the first round's detector and tries a gain
        # that depends on level only (a compressor): fewer unknowns, no
        # ripple along the input.
        # The bias round keeps the first round's detector and tries one
        # curve whose operating point moves with the envelope (a saturator
        # with a level-dependent bias): few unknowns, so the curve's loud
        # shape is pinned by all the data.
        rounds = [("dynamic_curve", DynConfig(input_coefs=24, level_coefs=16, fit_seconds=secs, symmetric=symmetric)),
                  ("bias_curve", BiasConfig(fit_seconds=secs / 2)),
                  ("dynamic_curve", DynConfig(input_coefs=8, level_coefs=24, fit_seconds=secs, seed=1,
                                              gain_only=True)),
                  ("dynamic_curve", DynConfig(input_coefs=32, level_coefs=24, fit_seconds=secs, seed=2,
                                              symmetric=symmetric))]
        if rec.available():
            # The general recurrent model is the fallback when the level-
            # dependent curve does not describe the target.
            steps = 300 if quick else 2000
            rounds += [("recurrent", rec.RNNConfig(hidden=24, steps=steps, lr=2e-3, seed=1)),
                       ("recurrent", rec.RNNConfig(hidden=32, steps=2 * steps, lr=1e-3, seed=2))]
        return rounds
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
    return [("wiener_hammerstein", replace(r, zero_dc=zero_dc)) for r in rounds]


LEVEL_FAMILIES = ("dynamic_curve", "bias_curve")


def _group(family: str) -> str:
    """Families that share a detector count as one when deciding whether a
    fallback family is worth trying."""
    return "level" if family in LEVEL_FAMILIES else family


def _latency(family: str, cfg, fs: int) -> int:
    if family in ("wiener_hammerstein", "dynamic_curve", "bias_curve") and cfg.oversampling > 1:
        return OversamplerSpec(fs, cfg.oversampling).latency
    return 0


def refine(capture: Capture, budget_s: float = 7200.0, quick: bool = False, progress=None,
           resume: bool = True) -> FitResult:
    say = progress or (lambda m: None)
    prof = capture.record["profile"]
    fs = capture.record["render"]["sample_rate_hz"]
    view = DatasetView(capture.record["splits"], "fit")
    target = CLONE["esr"]["linear" if prof["linear"] else "nonlinear"]
    rounds = schedule(prof, fs, quick, zero_dc=blocks_dc(capture.measurement),
                      symmetric=makes_no_even_harmonics(capture.measurement))
    pairs = {}

    def split_pairs(latency):
        if latency not in pairs:
            pairs[latency] = (aligned_pairs(view, "train", latency), aligned_pairs(view, "dev", latency))
        return pairs[latency]

    t0 = time.monotonic()
    best = None
    detector_from = None
    history: list[float] = []
    round_times: list[float] = []
    result = FitResult(None, rounds[0][0])
    key = f"fit_{capture.record['id']}"
    done = 0
    state = checkpoint.load(key) if resume else None
    if state:
        from ..package import load_package
        best = (state["best_score"], load_package(state["best_model"])[1])
        if best[1].family in LEVEL_FAMILIES:
            detector_from = best[1]
        history, round_times, done = state["history"], state["round_times"], state["done"]
        t0 -= state["elapsed"]
        say(f"resuming after round {done} (best dev ESR {best[0]:.3e})")

    def keep(i, finished=False):
        from ..package import save_package
        manifest = save_package(best[1], capture=capture.record, config_extra={"checkpoint": key})
        checkpoint.save(key, {"best_score": best[0], "best_model": manifest["id"], "history": history,
                              "round_times": round_times, "done": i, "elapsed": time.monotonic() - t0,
                              "finished": finished, "stop_reason": result.stop_reason,
                              "budget_exhausted": result.budget_exhausted})

    for i, (family, cfg) in enumerate(rounds, 1):
        if state and state.get("finished"):
            result.stop_reason, result.budget_exhausted = state["stop_reason"], state["budget_exhausted"]
            break
        if i <= done:
            continue
        if best is not None and _group(family) != _group(best[1].family) and best[0] <= MARGIN * target:
            # A fallback family is only worth its cost when the current one
            # misses the threshold.
            result.stop_reason = "dev ESR meets the threshold with margin"
            break
        if (family == "wiener_hammerstein" and best is not None and best[1].family == family
                and cfg.branches < len(best[1].branches)):
            # A parallel structure already fits better; fewer branches cannot.
            continue
        elapsed = time.monotonic() - t0
        if round_times and elapsed + round_times[-1] > budget_s:
            # The next round would likely overrun the compute budget.
            result.stop_reason = "compute budget used"
            result.budget_exhausted = best[0] > target
            break
        round_start = time.monotonic()
        say(f"round {i}: {family} {cfg}")
        train, dev = split_pairs(_latency(family, cfg, fs))
        if family == "fir":
            model = fit_fir(train, cfg["taps"], fs)
        elif family == "recurrent":
            left = budget_s - (time.monotonic() - t0)
            prev = best[1] if best and best[1].family == "recurrent" and best[1].hidden == cfg.hidden else None
            model = rec.fit_recurrent(train, fs, replace(cfg, time_limit_s=max(60.0, left * 0.8)),
                                      init=prev, progress=say)
        elif family == "dynamic_curve":
            model = fit_dynamic(train, fs, cfg, progress=say, start=detector_from)
        elif family == "bias_curve":
            if detector_from is None:
                continue
            model = fit_bias(train, fs, cfg, detector_from, progress=say)
        else:
            left = budget_s - (time.monotonic() - t0)
            model = fit_wh(train, fs, replace(cfg, time_limit_s=max(60.0, left * 0.8)), progress=say,
                           linear_ir=quiet_ir(capture.measurement))
        if family in LEVEL_FAMILIES:
            # Later level-dependent rounds keep the first one's detector.
            detector_from = detector_from or model
        if model.latency != _latency(family, cfg, fs):
            dev = split_pairs(model.latency)[1]      # the fit chose another rate
        score = dev_esr(model, dev)
        round_times.append(time.monotonic() - round_start)
        say(f"round {i}: dev ESR {score:.3e}")
        if best is None or score < best[0]:
            best = (score, model)
        history.append(best[0])
        if resume:
            keep(i)
        structure = {"wiener_hammerstein": STRUCTURE_ESR, "dynamic_curve": DYNAMIC_STRUCTURE_ESR,
                     "bias_curve": DYNAMIC_STRUCTURE_ESR}
        goal = (min(MARGIN * target, structure[family]) if family in structure
                else MARGIN * target)
        if best[0] <= goal:
            result.stop_reason = "dev ESR meets the threshold with margin"
            break
        if len(history) > VERDICT["stall_rounds"]:
            old = history[-1 - VERDICT["stall_rounds"]]
            if (old - history[-1]) / old < VERDICT["stall_improvement"]:
                result.stop_reason = "dev ESR stalled"
                result.budget_exhausted = True
                break
        if time.monotonic() - t0 > budget_s:
            result.stop_reason = "compute budget used"
            result.budget_exhausted = True
            break
    else:
        result.stop_reason = result.stop_reason or "all refinement rounds used"
        result.budget_exhausted = best[0] > target
    if resume and not (state and state.get("finished")):
        keep(len(rounds), finished=True)
    result.model = best[1]
    result.family = best[1].family
    result.history = history
    result.seconds = time.monotonic() - t0
    return result
