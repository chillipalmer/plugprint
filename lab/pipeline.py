"""End to end: capture, fit, package, validate. Returns the report record."""
from __future__ import annotations

import time

from . import records
from .capture import Capture, load_capture, run_capture
from dataclasses import replace

from . import adaptive as adaptive_mod
from .dataset import DatasetConfig
from .fit import checkpoint
from .fit.refine import refine
from .measure import MeasureConfig
from .models.dsp import OVERSAMPLE
from .package import load_package, save_package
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
                     resume: bool = True, grade: str | None = None, start=None) -> dict:
    early = profile_verdict(capture.record["profile"])
    if early:
        return unmodellable_report(capture, early)
    fit = refine(capture, budget_s=budget_s, quick=quick, progress=progress, resume=resume, grade=grade,
                 start=start)
    fit_info = {"dev_esr_history": fit.history, "stop_reason": fit.stop_reason,
                "budget_exhausted": fit.budget_exhausted, "stalled": fit.stalled, "seconds": round(fit.seconds, 1)}
    # The default (authentic) clone copies the target's aliasing; the
    # enhanced one plays the same parts through the clean 16x cascade.
    authentic = fit.model
    enhanced = enhanced_variant(authentic)
    manifest = save_package(authentic, capture=capture.record,
                            config_extra={"fit": fit_info, "aliasing_mode": "authentic"})
    say = progress or (lambda m: None)
    second = None
    if enhanced is not authentic:
        say("enhanced clone")
        man2 = save_package(enhanced, capture=capture.record,
                            config_extra={"fit": fit_info, "aliasing_mode": "enhanced",
                                          "authentic_model": manifest["id"]})
        second = validate(capture, man2, enhanced, fit_history=fit.history, budget_exhausted=fit.budget_exhausted,
                          stalled=fit.stalled, progress=progress, aliasing_mode="enhanced")
    say("authentic clone")
    report = validate(capture, manifest, authentic, fit_history=fit.history,
                      budget_exhausted=fit.budget_exhausted, stalled=fit.stalled, progress=progress,
                      aliasing_mode="authentic", enhanced=second)
    checkpoint.clear(f"fit_{capture.record['id']}")
    return report


def enhanced_variant(model):
    """The same fitted parts played through the clean 16x cascade (the
    enhanced clone), or the model itself when it already is one or has no
    oversampler to change."""
    if not hasattr(model, "variant"):
        return model
    if (model.oversampling, getattr(model, "os_filter", None)) == (OVERSAMPLE, None):
        return model
    return model.variant(OVERSAMPLE, None)


def run(kind: str, ref: str, preset: str = "full", budget_s: float = 7200.0, progress=None,
        resume: bool = True, backend=None, grade: str | None = None, adaptive: bool = False,
        exclude_families: tuple[str, ...] = ()) -> dict:
    """With `resume`, a run of the same target and preset that was stopped
    part way (by the same code version) reuses its capture and continues
    fitting after its last finished round. Pass `backend` to render through
    an already configured backend (a plugin at fixed settings) instead of
    opening one by kind and ref. With `adaptive`, a clone that is not a pass
    gets up to three rounds of probes aimed at its misses (lab.adaptive).
    `exclude_families` leaves training families out (ablations)."""
    t0 = time.monotonic()
    backend = backend if backend is not None else open_backend(kind, ref)
    key = f"run_{kind}_{ref}_{preset}" + ("_no_" + "_".join(exclude_families) if exclude_families else "")
    state = checkpoint.load(key) if resume else None
    if state:
        capture = load_capture(state["capture_id"])
        if progress:
            progress(f"resuming with capture {state['capture_id']}")
    else:
        dcfg = replace(DatasetConfig.preset(preset), exclude_families=tuple(exclude_families))
        capture = run_capture(backend, MeasureConfig.preset(preset), dcfg, progress=progress)
        if resume:
            checkpoint.save(key, {"capture_id": capture.record["id"]})
    share = 1.0 - adaptive_mod.EXTRA_SHARE if adaptive else 1.0
    report = fit_and_validate(capture, budget_s=share * (budget_s - (time.monotonic() - t0)),
                              quick=preset == "quick", progress=progress, resume=resume, grade=grade)
    if adaptive and report["verdict"]["outcome"] != "pass" and report.get("model_id"):
        def refit(cap, seconds, start):
            return fit_and_validate(cap, budget_s=seconds, quick=preset == "quick", progress=progress,
                                    resume=resume, grade=grade, start=start)
        report = adaptive_mod.run_adaptive(capture, backend, report, lambda r: load_package(r["model_id"])[1],
                                           refit, budget_s=budget_s - (time.monotonic() - t0), progress=progress)
    checkpoint.clear(key)
    return report


__all__ = ["fit_and_validate", "load_capture", "run", "unmodellable_report"]
