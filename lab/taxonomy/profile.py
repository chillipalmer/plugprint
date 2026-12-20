"""Classify a target from its measurement.

Every decision compares a measured difference with a tolerance that is never
tighter than the repeatability floor allows. The evidence behind each decision
is returned with the profile so a report can show it.
"""
from __future__ import annotations

import math

import numpy as np

from ..analysis import core as A
from ..measure import Measurement

TOLERANCES = {
    "stochastic_floor_db": -60.0,       # repeat null shallower than this: stochastic
    "time_variance_db": -100.0,         # offset null deeper than max(this, floor + 6): time-invariant
    "linear_level_db": 0.01,            # sweep magnitude agreement across levels
    "linear_level_deg": 0.1,            # sweep phase agreement across levels
    "linear_harmonic_dbc": -100.0,      # any harmonic above this: nonlinear
    "linear_gain_spread_db": 0.01,      # fundamental gain spread across the ladder
    "static_flatness_db": 0.05,         # small-signal response flatness for a static target
    "static_phase_deg": 0.5,
    "static_hysteresis_fs": 1e-3,       # rising vs falling transfer branches
    "long_memory_db": -40.0,            # history difference after a 100 ms guard
    "borderline_memory_db": 10.0,       # this close to long_memory_db, both model kinds are tried
    "ir_tail_db": -60.0,
    "rate_magnitude_db": 0.05,
    "rate_harmonic_db": 0.1,
    "block_null_db": -120.0,
    "max_memory_s": 2.0,
}


def _floor_margin(floor_db: float, minimum: float) -> float:
    return max(minimum, floor_db + 6.0) if math.isfinite(floor_db) else minimum


# Leads shorter than this come from linear-phase filters ringing ahead of a
# loud step's harmonics, or a fast compressor's onset, not from a level
# detector that looks ahead (a real FET compressor led by 4 samples, a real
# limiter by 9).
MIN_LOOKAHEAD_SAMPLES = 8


def _lookahead(m: Measurement) -> int:
    lead = int(m.checks.get("lookahead", {}).get("lead_samples", 0))
    return lead if lead >= MIN_LOOKAHEAD_SAMPLES else 0


def behaviour_profile(m: Measurement, tol: dict | None = None) -> dict:
    t = {**TOLERANCES, **(tol or {})}
    fs = m.config.sample_rate
    grid = np.array(m.config.freqs)
    ev: dict = {}

    deterministic = m.floor_db < t["stochastic_floor_db"]
    ev["repeat_null_db"] = m.floor_db

    ti_null = m.checks["time_invariance_null_db"]
    time_invariant = ti_null < _floor_margin(m.floor_db, t["time_variance_db"])
    ev["time_invariance_null_db"] = ti_null

    # Linearity: sweeps agree across levels, no harmonics, constant fundamental gain.
    responses = {lvl: A.response(h, grid, fs, m.latency) for lvl, h in m.sweeps.items()}
    levels = sorted(responses)
    ref = responses[levels[-1]]
    sweep_db = max(float(np.max(np.abs(A.db(responses[l]) - A.db(ref)))) for l in levels)
    sweep_deg = max(float(np.max(np.abs(np.degrees(np.angle(responses[l] / ref))))) for l in levels)
    worst_harm = -math.inf
    spread = 0.0
    by_freq: dict[float, list] = {}
    for (f, lvl), res in m.tones.items():
        h = np.abs(res["harmonics"])
        valid = ~np.isnan(h)
        if valid.sum() > 1:
            worst_harm = max(worst_harm, float(np.max(A.db(h[1:][valid[1:]]) - A.db(h[0]))))
        by_freq.setdefault(f, []).append(A.db(abs(res["gain"])))
    for gains in by_freq.values():
        spread = max(spread, float(np.max(gains) - np.min(gains)))
    tol_db = max(t["linear_level_db"], 0.0)
    linear = (sweep_db < tol_db and sweep_deg < t["linear_level_deg"]
              and worst_harm < t["linear_harmonic_dbc"] and spread < t["linear_gain_spread_db"])
    ev.update(sweep_level_diff_db=sweep_db, sweep_level_diff_deg=sweep_deg,
              worst_harmonic_dbc=worst_harm, fundamental_gain_spread_db=spread)

    # Memory.
    small = responses[levels[0]]
    mag = A.db(small)
    flat_db = float(np.max(mag) - np.min(mag))
    phase = np.degrees(np.angle(small * np.sign(np.real(np.mean(small)) or 1.0)))
    phase_dev = float(np.max(np.abs(phase)))
    top = max(m.transfer)
    curve = A.transfer_curve(m.transfer[top]["x"], m.transfer[top]["y"])
    both = ~np.isnan(curve["rising"]) & ~np.isnan(curve["falling"])
    hysteresis = float(np.max(np.abs(curve["rising"][both] - curve["falling"][both]))) if both.any() else 0.0
    hist = m.checks["history"]
    h_ref = m.sweeps[max(m.sweeps)]
    ir_s = A.ir_length(h_ref, m.latency, t["ir_tail_db"]) / fs
    memory_s = max(ir_s, hist["settle_s"])
    if hist["after_guard_db"] > t["long_memory_db"]:
        memory = "long"
    elif flat_db < t["static_flatness_db"] and phase_dev < t["static_phase_deg"] and hysteresis < t["static_hysteresis_fs"]:
        memory = "static"
    else:
        memory = "short"
    ev.update(small_signal_flatness_db=flat_db, small_signal_phase_deg=phase_dev, hysteresis_fs=hysteresis,
              history_after_guard_db=hist["after_guard_db"], history_settle_s=hist["settle_s"],
              ir_length_s=ir_s)

    rate = m.checks["rate"]
    rate_dependent = (rate["magnitude_diff_db"] > t["rate_magnitude_db"]
                      or rate["harmonic_diff_db"] > t["rate_harmonic_db"])
    block_dependent = m.checks["block"]["null_db"] > _floor_margin(m.floor_db, t["block_null_db"])
    ev.update(rate_magnitude_diff_db=rate["magnitude_diff_db"], rate_harmonic_diff_db=rate["harmonic_diff_db"],
              block_null_db=m.checks["block"]["null_db"])

    profile = {
        "linear": bool(linear),
        "memory": memory,
        "memory_seconds": round(float(memory_s), 4),
        # A history difference near the long-memory line: the level-dependent
        # and the static families are both scheduled.
        # Not when a lookahead was measured: gain that moves before its cause
        # is level-dependent whatever the history difference reads.
        "memory_borderline": bool(not linear and not _lookahead(m)
                                  and abs(hist["after_guard_db"] - t["long_memory_db"])
                                  <= t["borderline_memory_db"]),
        "time_invariant": bool(time_invariant),
        "deterministic": bool(deterministic),
        "rate_dependent": bool(rate_dependent),
        "block_size_dependent": bool(block_dependent),
        "repeatability_floor_db": _finite(m.floor_db),
        "latency_samples": int(m.align),
        "lookahead_samples": _lookahead(m),
        "reported_latency_samples": m.reported_latency,
        "onset_samples": int(m.latency),
        "effect_delay_samples": int(m.effect_delay),
        "headroom_ok": bool(m.headroom_ok),
        "evidence": {k: _finite(v) for k, v in ev.items()},
    }
    return profile


def _finite(v: float) -> float:
    v = float(v)
    if math.isinf(v):
        return -400.0 if v < 0 else 400.0
    return round(v, 6)
