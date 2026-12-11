"""Authentic aliasing: pick the oversampler that makes a fitted model fold
its harmonics back into the audio band as the target does.

Models are fitted through the clean 16x half-band cascade. Many effects run
their nonlinear stages at the base rate or through a short filter, and their
alias products are part of their sound, so the default (authentic) clone
plays the same fitted parts through the oversampler whose alias products best
match the target's measured ones. The enhanced clone keeps the clean cascade.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from ..analysis import core as A
from ..measure import Measurement, tone_signal
from ..models import dsp

#: alias products below this are inaudible and count as absent on both sides
FLOOR_DBC = -100.0
FACTORS = (2, 4, 8, 16)
TAPS_PER_PHASE = (4, 8, 16, 32, 56)
STOP_DB = (40.0, 60.0, 80.0, 100.0, 140.0)
SCREEN_TONES = 8
FINAL_TONES = 32
FINALISTS = 6


def candidates() -> list[tuple[int, dict | None]]:
    """(factor, filter) pairs; the clean half-band cascade at 16x first."""
    out: list[tuple[int, dict | None]] = [(dsp.OVERSAMPLE, None), (1, {"kind": "none"})]
    out += [(f, None) for f in FACTORS if f != dsp.OVERSAMPLE]
    out += [(f, {"kind": "kaiser", "taps_per_phase": t, "stop_db": s})
            for f, t, s in itertools.product(FACTORS, TAPS_PER_PHASE, STOP_DB)]
    return out


def supports_variants(model) -> bool:
    return hasattr(model, "variant")


def _clip(v: float) -> float:
    return max(v, FLOOR_DBC) if math.isfinite(v) else FLOOR_DBC


def target_tones(m: Measurement) -> dict:
    return {k: r["fold_db"] for k, r in m.tones.items()}


def aliases(target: Measurement) -> bool:
    """True when any measured tone folds products above the floor."""
    return any(_clip(v) > FLOOR_DBC for v in target_tones(target).values())


def _pick(target: Measurement, count: int) -> list:
    """Tones to compare: the ones with the strongest target aliasing, then an
    even spread of the rest (a clone must not alias where the target does not)."""
    tones = sorted(target.tones.items(), key=lambda kv: -_clip(kv[1]["fold_db"]))
    loud = [k for k, r in tones if _clip(r["fold_db"]) > FLOOR_DBC][: count // 2]
    rest = [k for k, _ in tones if k not in loud]
    step = max(1, len(rest) // max(1, count - len(loud)))
    return loud + rest[::step][: count - len(loud)]


def clone_fold(model, target: Measurement, keys) -> dict:
    """The model's folded products for the given (frequency, level) tones,
    measured as the target's were."""
    cfg = target.config
    fs = cfg.sample_rate
    out = {}
    for f, lvl in keys:
        sig, k = tone_signal(f, lvl, cfg, model.latency)
        y = model.process(sig.samples.astype(np.float64))
        w = int(cfg.warmup_s * fs)
        n = cfg.tone_fft
        res = A.analyse_tone(y[w + model.latency:w + model.latency + n], sig.samples[w:w + n], k, cfg.harmonics)
        out[(f, lvl)] = res["fold_db"]
    return out


def mismatch(clone: dict, target: dict) -> float:
    """Mean absolute difference in dB of the folded products, each floored
    at FLOOR_DBC (so two inaudible levels agree)."""
    return float(np.mean([abs(_clip(clone[k]) - _clip(target[k])) for k in clone]))


def choose(model, target: Measurement, say=None) -> tuple[int, dict | None, float]:
    """(factor, filter, mismatch dB) of the oversampler whose alias products
    best match the target's. The clean cascade is kept when the target does
    not alias or no candidate does clearly better."""
    return rank(model, target, say)[0]


def rank(model, target: Measurement, say=None) -> list[tuple[int, dict | None, float]]:
    """The finalists as (factor, filter, mismatch dB), best first; the first
    is the choice (the clean cascade when no candidate does clearly better).
    Fold levels depend on the fitted curve as well as the filter, so close
    finalists are worth telling apart by fitting through them (lab.fit.refine)."""
    say = say or (lambda m: None)
    if not supports_variants(model) or not aliases(target):
        return [(model.oversampling, getattr(model, "os_filter", None), 0.0)]
    tf = target_tones(target)
    screen = _pick(target, SCREEN_TONES)
    scored = []
    for factor, filt in candidates():
        v = model.variant(factor, filt)
        scored.append((mismatch(clone_fold(v, target, screen), tf), factor, filt))
    scored.sort(key=lambda t: t[0])
    final = _pick(target, FINAL_TONES)
    clean = (dsp.OVERSAMPLE, None)
    finalists = scored[:FINALISTS] + [s for s in scored if (s[1], s[2]) == clean][:1]
    out = []
    for _, factor, filt in finalists:
        if (factor, filt) == clean:
            continue
        e = mismatch(clone_fold(model.variant(factor, filt), target, final), tf)
        say(f"aliasing: {factor}x {describe(filt)} mismatch {e:.2f} dB")
        out.append((factor, filt, e))
    out.sort(key=lambda c: c[2])
    e_clean = mismatch(clone_fold(model.variant(*clean), target, final), tf)
    if not out or out[0][2] >= e_clean - 0.5:
        return [(dsp.OVERSAMPLE, None, e_clean)] + out
    return out + [(dsp.OVERSAMPLE, None, e_clean)]


def describe(filt: dict | None) -> str:
    if filt is None:
        return "half-band cascade"
    if filt["kind"] == "none":
        return "no oversampling"
    return f"Kaiser {filt['taps_per_phase']} taps per phase, {filt['stop_db']:.0f} dB"
