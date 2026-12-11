"""End to end: capture, fit, package, validate. Returns the report record."""
from __future__ import annotations

import time

from . import records
from .capture import Capture, load_capture, run_capture
from .dataset import DatasetConfig
from .fit import checkpoint
from .fit.refine import refine
from .measure import MeasureConfig
from .package import save_package
from .render import open_backend
from .validate.run import profile_verdict, validate


def unmodellable_report(capture: Capture, verdict: dict) -> dict:
    report = {
        "schema": "plugprint.report/1", "id": records.new_id("rep"), "created_utc": records.utc_now(),
        "code_version": records.code_version(), "target": capture.record["target"],
        "capture_id": capture.record["id"], "model_id": None,
        "floor_db": capture.record["profile"]["repeatability_floor_db"],
        "metrics": {"profile": {k: v for k, v in capture.record["profile"].items() if k != "evidence"}},
        "checks": [], "verdict": {"limitations": [], **verdict}, "failure_cases": [],
    }
    records.write_record(report)
    return report


def fit_and_validate(capture: Capture, budget_s: float = 7200.0, quick: bool = False, progress=None,
                     resume: bool = True, grade: str | None = None) -> dict:
    early = profile_verdict(capture.record["profile"])
    if early:
        return unmodellable_report(capture, early)
    fit = refine(capture, budget_s=budget_s, quick=quick, progress=progress, resume=resume, grade=grade)
    manifest = save_package(fit.model, capture=capture.record,
                            config_extra={"fit": {"dev_esr_history": fit.history, "stop_reason": fit.stop_reason,
                                                  "budget_exhausted": fit.budget_exhausted,
                                                  "stalled": fit.stalled,
                                                  "seconds": round(fit.seconds, 1)}})
    report = validate(capture, manifest, fit.model, fit_history=fit.history,
                      budget_exhausted=fit.budget_exhausted, stalled=fit.stalled, progress=progress)
    checkpoint.clear(f"fit_{capture.record['id']}")
    return report


def run(kind: str, ref: str, preset: str = "full", budget_s: float = 7200.0, progress=None,
        resume: bool = True, backend=None, grade: str | None = None) -> dict:
    """With `resume`, a run of the same target and preset that was stopped
    part way (by the same code version) reuses its capture and continues
    fitting after its last finished round. Pass `backend` to render through
    an already configured backend (a plugin at fixed settings) instead of
    opening one by kind and ref."""
    t0 = time.monotonic()
    backend = backend if backend is not None else open_backend(kind, ref)
    key = f"run_{kind}_{ref}_{preset}"
    state = checkpoint.load(key) if resume else None
    if state:
        capture = load_capture(state["capture_id"])
        if progress:
            progress(f"resuming with capture {state['capture_id']}")
    else:
        capture = run_capture(backend, MeasureConfig.preset(preset), DatasetConfig.preset(preset),
                              progress=progress)
        if resume:
            checkpoint.save(key, {"capture_id": capture.record["id"]})
    report = fit_and_validate(capture, budget_s=budget_s - (time.monotonic() - t0), quick=preset == "quick",
                              progress=progress, resume=resume, grade=grade)
    checkpoint.clear(key)
    return report


__all__ = ["fit_and_validate", "load_capture", "run", "unmodellable_report"]
