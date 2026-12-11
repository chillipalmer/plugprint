"""Validation run: clone measurement, test-split ESR, stability, reload and
reproducibility checks, then the verdict and the report record."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import records
from ..analysis.core import esr
from ..capture import Capture
from ..dataset import DatasetView
from ..measure import measure
from ..models.base import Model
from ..package import load_package
from .backend import ModelBackend
from .compare import compare
from .grades import grade
from .thresholds import CLONE, VERDICT


def profile_verdict(profile: dict) -> dict | None:
    """Unmodellable before any fit, when the profile rules out snapshot mode."""
    ev = profile.get("evidence", {})
    if not profile["deterministic"]:
        return {"outcome": "unmodellable", "failing_property": "stochastic",
                "reasons": [f"repeat null {profile['repeatability_floor_db']:.1f} dB is shallower than "
                            f"{VERDICT['stochastic_null_db']:.0f} dB: output differs between identical renders"],
                "evidence": {"repeat_null_db": profile["repeatability_floor_db"]},
                "suggested_mode": "deep capture with a noise profile"}
    if not profile["time_invariant"]:
        return {"outcome": "unmodellable", "failing_property": "time_varying",
                "reasons": [f"the same input at a 0.37 s offset gives a different output "
                            f"(null {ev.get('time_invariance_null_db', 0):.1f} dB)"],
                "evidence": {"time_invariance_null_db": ev.get("time_invariance_null_db")},
                "suggested_mode": "modulation capture"}
    if profile["memory_seconds"] > VERDICT["max_memory_s"]:
        return {"outcome": "unmodellable", "failing_property": "long_memory",
                "reasons": [f"memory of {profile['memory_seconds']:.2f} s exceeds {VERDICT['max_memory_s']} s"],
                "evidence": {"memory_seconds": profile["memory_seconds"]},
                "suggested_mode": "dynamic capture"}
    if profile["block_size_dependent"]:
        return {"outcome": "unmodellable", "failing_property": "block_size_dependent",
                "reasons": [f"output changes with block size (null {ev.get('block_null_db', 0):.1f} dB)"],
                "evidence": {"block_null_db": ev.get("block_null_db")},
                "suggested_mode": "host-level investigation"}
    return None


def stability(model: Model, fs: int, headroom_ok: bool, seconds: float = 60.0) -> dict:
    rng = np.random.default_rng(1234)
    n = int(seconds * fs)
    tests = {"silence": np.zeros(n), "full_scale_noise": rng.uniform(-1, 1, n)}
    if headroom_ok:
        burst = np.zeros(n)
        for start in range(0, n, fs):
            burst[start:start + fs // 10] = 2.0 * rng.uniform(-1, 1, fs // 10)
        tests["plus6_bursts"] = burst
    out = {"non_finite": 0, "dc_drift_fs": 0.0, "tail_rms_fs": 0.0, "peak_fs": 0.0}
    for x in tests.values():
        # Each test is followed by 2 s of silence; any offset left in the last
        # second of that silence is drift the model holds on to, and anything
        # else left there is ringing or oscillation.
        y = model.process(np.concatenate([x, np.zeros(2 * fs)]))
        out["non_finite"] += int(np.count_nonzero(~np.isfinite(y)))
        y = np.where(np.isfinite(y), y, 0.0)
        tail = y[-fs:]
        dc = float(np.mean(tail))
        out["dc_drift_fs"] = max(out["dc_drift_fs"], abs(dc))
        out["tail_rms_fs"] = max(out["tail_rms_fs"], float(np.sqrt(np.mean((tail - dc) ** 2))))
        out["peak_fs"] = max(out["peak_fs"], float(np.max(np.abs(y))) if len(y) else 0.0)
    out["passed"] = (out["non_finite"] == 0 and out["dc_drift_fs"] < CLONE["stability_dc_fs"]
                     and out["tail_rms_fs"] < CLONE["stability_tail_rms_fs"]
                     and out["peak_fs"] < CLONE["stability_max_peak_fs"])
    return out


def test_split_esr(model: Model, view: DatasetView, latency_offset: int,
                  levels: list | None = None) -> tuple[float, list]:
    """Pooled and per-segment ESR. Pass `levels` to collect each segment's
    target RMS level in dBFS, so quiet segments can be reported apart: the
    pooled ESR is dominated by the loud ones."""
    num = den = 0.0
    per_segment = []
    for x, y, warm in view.pairs("test"):
        p = model.process(x)
        if latency_offset:
            p = p[latency_offset:]
            y = y[:len(p)]
        a, b = y[warm:], p[warm:len(y)]
        e = float(np.sum((a - b) ** 2))
        d = float(np.sum(a ** 2))
        num, den = num + e, den + d
        per_segment.append(e / d if d else math.inf)
        if levels is not None:
            levels.append(10 * math.log10(max(d / max(len(a), 1), 1e-30)))
    return (num / den if den else math.inf), per_segment


def validate(capture: Capture, manifest: dict, model: Model, *, fit_history: list[float],
             budget_exhausted: bool, stalled: bool = False, progress=None, aliasing_mode: str = "authentic",
             enhanced: dict | None = None) -> dict:
    """Validate one package. `aliasing_mode` picks the aliasing row: an
    authentic clone must match the target's alias products, an enhanced one
    may only stay below them. `enhanced` is the report of the enhanced
    package made from the same fit, summarised in this one."""
    say = progress or (lambda m: None)
    prof = capture.record["profile"]
    family = "linear" if prof["linear"] else "nonlinear"
    target = capture.measurement
    view = DatasetView(capture.record["splits"], "validate")
    rows = []

    say("test split")
    levels: list[float] = []
    test_esr, per_segment = test_split_esr(model, view, model.latency, levels)
    limit = CLONE["esr"][family]
    rows.append({"name": "esr_test", "value": test_esr, "limit": limit, "passed": test_esr <= limit,
                 "core": True, "applicable": True,
                 "note": f"{10 * math.log10(max(test_esr, 1e-30)):.1f} dB over {len(per_segment)} test segments"})

    quiet = quiet_segments(per_segment, levels)
    quiet_ok = quiet["worst_esr"] is None or quiet["worst_esr"] <= limit
    rows.append({"name": "esr_quiet_segments", "value": quiet["worst_esr"], "limit": limit,
                 "passed": quiet_ok, "core": False, "applicable": quiet["count"] > 0,
                 "failing": "" if quiet_ok else
                 f"{quiet['count']} segments more than {quiet['below_loudest_db']:.0f} dB below the loudest",
                 "note": "worst ESR among the quiet test segments, so loud material cannot hide quiet errors"})

    say("clone measurement")
    pkg_model = lambda: load_package(manifest["id"])[1]
    backend = ModelBackend(pkg_model, manifest["latency_samples"], manifest.get("extra_delay_samples", 0),
                           capture.record["target"]["ref"],
                           capture.record["target"]["provenance"])
    ccfg = replace(target.config, repeats=1, rate_and_block_checks=False)
    clone = measure(backend, ccfg)
    rows += compare(target, clone, prof, family, aliasing_mode)

    floor = target.floor_db
    clone_null = 10 * math.log10(max(test_esr, 1e-30))
    rows.append({"name": "null_margin_db", "value": round(clone_null, 3),
                 "limit": None if math.isinf(floor) else round(floor, 3), "passed": True, "core": False,
                 "applicable": True,
                 "note": "clone null on test material beside the target's repeatability floor; a clone is never "
                         "scored better than the floor allows"})

    say("stability")
    st = stability(model, model.sample_rate, prof.get("headroom_ok", False))
    rows.append({"name": "stability", "value": st["dc_drift_fs"], "limit": CLONE["stability_dc_fs"],
                 "passed": st["passed"], "core": True, "applicable": True,
                 "note": f"{st['non_finite']} non-finite samples, tail RMS {st['tail_rms_fs']:.1e}, "
                         f"peak {st['peak_fs']:.2f} over 60 s each of silence, full-scale noise"
                         + (" and +6 dBFS bursts" if prof.get("headroom_ok") else "")})

    say("export and reload")
    x = view.pairs("test")[0][0][: model.sample_rate * 5]
    reloaded = load_package(manifest["id"], sample_rate=model.sample_rate)[1]
    same = np.array_equal(model.process(x), reloaded.process(x))
    rows.append({"name": "export_reload_bit_exact", "value": bool(same), "limit": True, "passed": same,
                 "core": True, "applicable": True})

    say("reproducibility")
    again, _ = test_split_esr(reloaded, view, model.latency)
    delta = abs(10 * math.log10(max(again, 1e-30)) - 10 * math.log10(max(test_esr, 1e-30)))
    rows.append({"name": "reproducibility_db", "value": round(delta, 6), "limit": CLONE["reproducibility_db"],
                 "passed": delta <= CLONE["reproducibility_db"], "core": True, "applicable": True})

    verdict = decide(rows, fit_history, budget_exhausted, stalled, list(zip(per_segment, levels)))
    graded = grade(test_esr, floor)
    if verdict["outcome"] not in ("pass", "pass_with_limits"):
        # A grade describes a working clone; without one the ESR alone says little.
        graded = {**graded, "name": None, "note": f"no grade: verdict is {verdict['outcome']}"}
    report = {
        "schema": "plugprint.report/1", "id": records.new_id("rep"), "created_utc": records.utc_now(),
        "code_version": records.code_version(), "target": capture.record["target"],
        "capture_id": capture.record["id"], "model_id": manifest["id"],
        "floor_db": -400.0 if math.isinf(floor) else round(floor, 3),
        "metrics": {"test_esr": test_esr, "test_esr_per_segment": per_segment,
                    "test_segment_rms_dbfs": [round(v, 2) for v in levels],
                    "quiet_segments": quiet, "grade": graded, "dev_esr_history": fit_history,
                    "aliasing_mode": aliasing_mode,
                    "oversampler": {"factor": int(getattr(model, "oversampling", 1)),
                                    "filter": getattr(model, "os_filter", None)},
                    **({"enhanced": {"report_id": enhanced["id"], "model_id": enhanced["model_id"],
                                     "outcome": enhanced["verdict"]["outcome"],
                                     "test_esr": enhanced["metrics"]["test_esr"],
                                     "grade": enhanced["metrics"]["grade"]["name"]}} if enhanced else {}),
                    "family": manifest["family"], "profile": {k: v for k, v in prof.items() if k != "evidence"}},
        "checks": [_clean(r) for r in rows],
        "verdict": verdict,
        "failure_cases": [{"check": r["name"], "range": r.get("failing", "")} for r in rows
                          if r["applicable"] and not r["passed"]],
    }
    records.write_record(report)
    return report


def quiet_segments(per_segment: list[float], levels: list[float], below_db: float = 12.0) -> dict:
    """Summary of the test segments more than `below_db` under the loudest
    one: their count and worst ESR (the esr_quiet_segments row)."""
    if not levels:
        return {"count": 0, "worst_esr": None, "below_loudest_db": below_db}
    top = max(levels)
    quiet = [e for e, lv in zip(per_segment, levels) if lv < top - below_db]
    worst = max(quiet) if quiet else None
    return {"count": len(quiet), "below_loudest_db": below_db,
            "worst_esr": None if worst is None or not math.isfinite(worst) else float(worst)}


def decide(rows: list[dict], history: list[float], budget_exhausted: bool, stalled: bool = False,
           segments: list[tuple[float, float]] | None = None) -> dict:
    """The verdict from the check rows and how fitting ended.

    pass / pass_with_limits: every core row passes (secondary misses listed).
    partially_modelled: only the test ESR fails among the core rows, and some
        test segments meet the ESR limit while others do not.
    budget_exhausted: a core row fails and the compute budget ran out.
    inconclusive: a core row fails and every model family tried stopped
        improving; better families may exist, so nothing is ruled out.
    fail: a core row fails while fitting was still improving or had budget.
    (unmodellable is reserved for profile verdicts: see profile_verdict.)
    `segments` is (ESR, RMS level dBFS) per test segment.
    """
    applicable = [r for r in rows if r["applicable"]]
    core_fail = [r for r in applicable if r["core"] and not r["passed"]]
    secondary_fail = [r for r in applicable if not r["core"] and not r["passed"]]
    limitations = [r["note"] for r in applicable if "limitation" in r.get("note", "")]
    base = {"failing_property": None, "suggested_mode": None}
    if not core_fail and not secondary_fail:
        return {"outcome": "pass", "reasons": ["every applicable threshold met"], "limitations": limitations, **base}
    if not core_fail:
        reasons = [f"{r['name']} {r['value']} exceeds {r['limit']}"
                   + (f" ({r['failing']})" if r.get("failing") else "") for r in secondary_fail]
        return {"outcome": "pass_with_limits", "reasons": reasons, "limitations": limitations + reasons, **base}
    reasons = [f"{r['name']} {r['value']} misses {r['limit']}" for r in core_fail]
    how = ("the compute budget ran out" if budget_exhausted else
           "every model family tried stopped improving" if stalled else
           "dev ESR is still improving by more than 10% per round" if _still_improving(history) else
           "compute budget not yet used")
    esr_row = next((r for r in core_fail if r["name"] == "esr_test"), None)
    if esr_row is not None and len(core_fail) == 1 and segments:
        good = [lv for e, lv in segments if e <= esr_row["limit"]]
        bad = [lv for e, lv in segments if e > esr_row["limit"]]
        if good and bad:
            part = (f"{len(good)} of {len(segments)} test segments meet the ESR limit "
                    f"(levels {min(good):.0f} to {max(good):.0f} dBFS); the others are at "
                    f"{min(bad):.0f} to {max(bad):.0f} dBFS")
            return {"outcome": "partially_modelled", "reasons": reasons + [part, how],
                    "limitations": limitations + [part], **base}
    if budget_exhausted:
        return {"outcome": "budget_exhausted", "reasons": reasons + [how], "limitations": limitations,
                "evidence": {"dev_esr_history": history}, "failing_property": None,
                "suggested_mode": "a larger compute budget"}
    if stalled:
        return {"outcome": "inconclusive", "reasons": reasons + [how], "limitations": limitations,
                "evidence": {"dev_esr_history": history}, "failing_property": None,
                "suggested_mode": "a richer model family or targeted experiments"}
    return {"outcome": "fail", "reasons": reasons + [how], "limitations": limitations, **base}


def _still_improving(history: list[float]) -> bool:
    if len(history) < 2:
        return True
    last = history[-1]
    prev = history[-2]
    return prev > 0 and (prev - last) / prev > VERDICT["stall_improvement"]


def _clean(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, (np.floating, float)):
            v = float(v)
            v = (-400.0 if v < 0 else 400.0) if math.isinf(v) else round(v, 9)
        elif isinstance(v, np.bool_):
            v = bool(v)
        out[k] = v
    return out
