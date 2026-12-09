"""End to end: capture, fit, package, validate. Returns the report record."""
from __future__ import annotations

import time

from . import records
from .capture import Capture, load_capture, run_capture
from .dataset import DatasetConfig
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


def fit_and_validate(capture: Capture, budget_s: float = 7200.0, quick: bool = False, progress=None) -> dict:
    early = profile_verdict(capture.record["profile"])
    if early:
        return unmodellable_report(capture, early)
    fit = refine(capture, budget_s=budget_s, quick=quick, progress=progress)
    manifest = save_package(fit.model, capture=capture.record,
                            config_extra={"fit": {"dev_esr_history": fit.history, "stop_reason": fit.stop_reason,
                                                  "budget_exhausted": fit.budget_exhausted,
                                                  "seconds": round(fit.seconds, 1)}})
    return validate(capture, manifest, fit.model, fit_history=fit.history,
                    budget_exhausted=fit.budget_exhausted, progress=progress)


def run(kind: str, ref: str, preset: str = "full", budget_s: float = 7200.0, progress=None) -> dict:
    t0 = time.monotonic()
    backend = open_backend(kind, ref)
    capture = run_capture(backend, MeasureConfig.preset(preset), DatasetConfig.preset(preset), progress=progress)
    report = fit_and_validate(capture, budget_s=budget_s - (time.monotonic() - t0), quick=preset == "quick",
                              progress=progress)
    return report


__all__ = ["fit_and_validate", "load_capture", "run", "unmodellable_report"]
