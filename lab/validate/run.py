"""The final exam: clone measurement, test-split ESR, stability, reload and
reproducibility checks, then the verdict and the report record.

This is the only place that opens the test split. It examines a saved,
frozen model package: the model is loaded from the package, so what is
graded is exactly what was saved. Each report records the test split's
fingerprint; when that test split has already examined another model, the
grade is marked provisional, because development that continued after an
exam may have been steered by it. Render a new test generation
(lab.capture.new_test_split) for an independent exam."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import records
from ..analysis.core import esr
from ..capture import Capture
from ..dataset import DatasetView, exam_fingerprint
from ..measure import measure
from ..models.base import Model
from ..package import load_package
from .backend import ModelBackend
from .compare import compare
from . import listening
from .grades import grade
from .thresholds import CLONE, VERDICT
from .verdict import decide, split_esr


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
    # Level-dependent targets (compressors) recover over seconds, but their
    # models carry that state; only fixed-filter models need a short memory.
    limit = VERDICT["max_dynamic_memory_s"] if profile.get("memory") == "long" else VERDICT["max_memory_s"]
    if profile["memory_seconds"] > limit:
        return {"outcome": "unmodellable", "failing_property": "long_memory",
                "reasons": [f"memory of {profile['memory_seconds']:.2f} s exceeds {limit:g} s"],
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
    """Pooled and per-segment ESR on the test split (see split_esr)."""
    return split_esr(model, view, "test", latency_offset, levels)


def validate(capture: Capture, manifest: dict, model: Model, *, fit_history: list[float],
             budget_exhausted: bool, stalled: bool = False, progress=None, aliasing_mode: str = "authentic",
             enhanced: dict | None = None, adaptive: list | None = None, budget: dict | None = None,
             knob: float | None = None, grid_role: str | None = None) -> dict:
    """Validate one package. `aliasing_mode` picks the aliasing row: an
    authentic clone must match the target's alias products, an enhanced one
    may only stay below them. `enhanced` is the report of the enhanced
    package made from the same fit, summarised in this one. `knob` is the
    displayed knob value to play a knob-conditioned package at (the
    capture's setting on a settings grid)."""
    say = progress or (lambda m: None)

    def frozen(sample_rate=None):
        m = load_package(manifest["id"], sample_rate=sample_rate)[1]
        return m.set_knob(knob) if knob is not None else m

    # The exam scores the frozen package, never an in-memory model.
    model = frozen(model.sample_rate)
    prof = capture.record["profile"]
    family = "linear" if prof["linear"] else "nonlinear"
    target = capture.measurement
    view = DatasetView(capture.record["splits"], "exam")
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
    pkg_model = lambda: frozen()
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
    reloaded = frozen(model.sample_rate)
    same = np.array_equal(model.process(x), reloaded.process(x))
    rows.append({"name": "export_reload_bit_exact", "value": bool(same), "limit": True, "passed": same,
                 "core": True, "applicable": True})

    say("reproducibility")
    again, _ = test_split_esr(reloaded, view, model.latency)
    delta = abs(10 * math.log10(max(again, 1e-30)) - 10 * math.log10(max(test_esr, 1e-30)))
    rows.append({"name": "reproducibility_db", "value": round(delta, 6), "limit": CLONE["reproducibility_db"],
                 "passed": delta <= CLONE["reproducibility_db"], "core": True, "applicable": True})

    verdict = decide(rows, fit_history, budget_exhausted, stalled, list(zip(per_segment, levels)))
    exam = exam_record(capture, manifest)
    if exam["reused"]:
        verdict = {**verdict, "limitations": verdict.get("limitations", []) + [
            f"the test split already examined {len(exam['earlier_models'])} other model(s); the grade is "
            "provisional until a new test generation is rendered"]}
    graded = grade(test_esr, floor, rows=rows, listening=listening.load(manifest["id"]))
    if verdict["outcome"] not in ("pass", "pass_with_limits"):
        # A grade describes a working clone; without one the ESR alone says little.
        graded = {**graded, "name": None, "relative": None,
                  "note": f"no grade: verdict is {verdict['outcome']}"}
    if exam["reused"]:
        graded = {**graded, "provisional": True}
    report = {
        "schema": "plugprint.report/1", "id": records.new_id("rep"), "created_utc": records.utc_now(),
        "code_version": records.code_version(), "target": capture.record["target"],
        "capture_id": capture.record["id"], "model_id": manifest["id"],
        "floor_db": -400.0 if math.isinf(floor) else round(floor, 3),
        "metrics": {"test_esr": test_esr, "test_esr_per_segment": per_segment,
                    "test_segment_rms_dbfs": [round(v, 2) for v in levels],
                    "quiet_segments": quiet, "grade": graded, "exam": exam, "dev_esr_history": fit_history,
                    "aliasing_mode": aliasing_mode,
                    "oversampler": {"factor": int(getattr(model, "oversampling", 1)),
                                    "filter": getattr(model, "os_filter", None)},
                    **({"enhanced": {"report_id": enhanced["id"], "model_id": enhanced["model_id"],
                                     "outcome": enhanced["verdict"]["outcome"],
                                     "test_esr": enhanced["metrics"]["test_esr"],
                                     "grade": enhanced["metrics"]["grade"]["name"]}} if enhanced else {}),
                    **({"adaptive": adaptive} if adaptive else {}),
                    **({"budget": budget} if budget else {}),
                    **({"consistency": capture.record["consistency"]} if "consistency" in capture.record else {}),
                    **({"grid": {"knob": model.knob["name"], "value": knob, "role": grid_role}}
                       if knob is not None else {}),
                    "family": manifest["family"], "profile": {k: v for k, v in prof.items() if k != "evidence"}},
        "checks": [_clean(r) for r in rows],
        "verdict": verdict,
        "failure_cases": [{"check": r["name"], "range": r.get("failing", "")} for r in rows
                          if r["applicable"] and not r["passed"]],
    }
    records.write_record(report)
    return report


def exam_record(capture: Capture, manifest: dict) -> dict:
    """Which test split this exam uses, and which other models it has
    already examined. The authentic and enhanced packages of one fit count
    as one model."""
    fp = exam_fingerprint(capture.record["splits"])
    this = {manifest["id"], manifest.get("config", {}).get("authentic_model")} - {None}
    earlier = []
    for rep in records.iter_records("reports"):
        ex = rep.get("metrics", {}).get("exam") or {}
        mid = rep.get("model_id")
        if ex.get("test_fingerprint") != fp or mid is None or mid in this:
            continue
        twin = _manifest_config(mid).get("authentic_model")
        if twin in this:
            continue
        if mid not in earlier:
            earlier.append(mid)
    return {"test_fingerprint": fp, "test_generation": int(capture.record.get("test_generation", 0)),
            "earlier_models": earlier, "reused": bool(earlier)}


def _manifest_config(model_id: str) -> dict:
    import json
    try:
        man = json.loads((records.data_root() / "models" / model_id / "model.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return man.get("config", {}) or {}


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


def exam_grid(pid: str, knob: str, model_id: str, progress=None, only: list[str] | None = None) -> list[dict]:
    """Examine a knob-conditioned package on every setting of its grid, held
    out ones included: each setting's sealed test split, with the package
    played at that setting's knob value. Returns one report per setting."""
    from .. import grid as grids
    from ..capture import load_capture

    say = progress or (lambda m: None)
    man, model = load_package(model_id)
    g = (man.get("config") or {}).get("grid") or {}
    if g.get("pid") != pid or g.get("knob") != knob or getattr(model, "knob", None) is None:
        raise ValueError(f"{model_id} is not a knob-conditioned model of the {pid} {knob} grid")
    pts = grids.points(pid, knob)
    problems = grids.check_shared(pts)
    if problems:
        raise grids.GridError("; ".join(problems))
    fitted = {f["label"]: f["capture_id"] for f in g.get("fit", [])}
    for p in pts:
        if p.role == "held_out" and p.label in fitted:
            raise ValueError(f"{p.label} is held out but the package says it was fitted on it")
        if p.role != "fit":
            continue
        # A capture with a newer test split keeps its parent's training data.
        root = records.read_record("captures", p.capture_id).get("parent_capture", p.capture_id)
        if fitted.get(p.label) != root:
            raise ValueError(f"{p.label}: the package was fitted on another capture ({fitted.get(p.label)}) "
                             "or never fitted on it")
    fit = man["config"].get("fit", {})
    out = []
    for p in grids.GridView(pts, "exam").settings():
        if only and p.label not in only:
            continue
        say(f"exam {p.label} ({p.role}, {knob} {p.value})")
        cap = load_capture(p.capture_id)
        rep = validate(cap, man, model, fit_history=fit.get("dev_esr_history", []),
                       budget_exhausted=fit.get("budget_exhausted", True), stalled=fit.get("stalled", False),
                       progress=say, knob=p.value, grid_role=p.role)
        out.append(rep)
    return out
