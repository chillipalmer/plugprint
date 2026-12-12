"""End to end: capture, fit, package, validate. Returns the report record."""
from __future__ import annotations

import time

from . import records
from .capture import Capture, load_capture, run_capture
from dataclasses import dataclass, replace

from . import adaptive as adaptive_mod
from .dataset import DatasetConfig
from .fit import checkpoint
from .fit.refine import refine
from .measure import MeasureConfig
from .models.dsp import OVERSAMPLE
from .package import load_package, save_package
from .render import open_backend
from .diagnose import diagnose, ensure_diagnostics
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


@dataclass
class Fitted:
    """A fitted clone, saved and frozen: the authentic package and, when
    the fit used an authentic oversampler, the enhanced one beside it."""
    capture: Capture
    manifest: dict
    model: object
    enhanced_manifest: dict | None
    enhanced_model: object | None
    history: list
    budget_exhausted: bool
    stalled: bool


def fit_clone(capture: Capture, budget_s: float = 7200.0, quick: bool = False, progress=None,
              resume: bool = True, grade: str | None = None, start=None) -> Fitted:
    """Fit and save; nothing here opens the test split."""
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
    man2 = None
    if enhanced is not authentic:
        man2 = save_package(enhanced, capture=capture.record,
                            config_extra={"fit": fit_info, "aliasing_mode": "enhanced",
                                          "authentic_model": manifest["id"]})
    return Fitted(capture, manifest, authentic, man2, enhanced if man2 else None, fit.history,
                  fit.budget_exhausted, fit.stalled)


def diagnose_fitted(fitted: Fitted, progress=None) -> dict:
    return diagnose(fitted.capture, fitted.manifest, fitted.model, fit_history=fitted.history,
                    budget_exhausted=fitted.budget_exhausted, stalled=fitted.stalled, progress=progress)


def examine(fitted: Fitted, progress=None, adaptive: list | None = None, budget: dict | None = None) -> dict:
    """The final exam of a frozen clone (lab.validate.run): the enhanced
    package first, then the authentic one, whose report is returned."""
    say = progress or (lambda m: None)
    second = None
    if fitted.enhanced_manifest is not None:
        say("enhanced clone")
        second = validate(fitted.capture, fitted.enhanced_manifest, fitted.enhanced_model,
                          fit_history=fitted.history, budget_exhausted=fitted.budget_exhausted,
                          stalled=fitted.stalled, progress=progress, aliasing_mode="enhanced")
    say("authentic clone")
    report = validate(fitted.capture, fitted.manifest, fitted.model, fit_history=fitted.history,
                      budget_exhausted=fitted.budget_exhausted, stalled=fitted.stalled, progress=progress,
                      aliasing_mode="authentic", enhanced=second, adaptive=adaptive, budget=budget)
    # The fit's checkpoint goes once the clone has been examined, so a run
    # stopped during the exam resumes without fitting again.
    checkpoint.clear(f"fit_{fitted.capture.record['id']}")
    return report


def fit_and_validate(capture: Capture, budget_s: float = 7200.0, quick: bool = False, progress=None,
                     resume: bool = True, grade: str | None = None, start=None) -> dict:
    """Fit, then the final exam."""
    early = profile_verdict(capture.record["profile"])
    if early:
        return unmodellable_report(capture, early)
    fitted = fit_clone(capture, budget_s, quick, progress, resume, grade, start)
    return examine(fitted, progress)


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
        exclude_families: tuple[str, ...] = (), extra_families: tuple[str, ...] = (),
        test_generation: int = 0) -> dict:
    """With `resume`, a run of the same target and preset that was stopped
    part way (by the same code version) reuses its capture and continues
    fitting after its last finished round. Pass `backend` to render through
    an already configured backend (a plugin at fixed settings) instead of
    opening one by kind and ref. With `adaptive`, a clone that is not a pass
    gets up to three rounds of probes aimed at its misses (lab.adaptive).
    `exclude_families` leaves training families out (ablations);
    `extra_families` adds optional ones (lab.dataset.EXTRA_FAMILIES).
    `test_generation` renders the test split with that generation's seeds,
    for a re-examination no earlier development has seen."""
    t0 = time.monotonic()
    backend = backend if backend is not None else open_backend(kind, ref)
    key = f"run_{kind}_{ref}_{preset}" + ("_no_" + "_".join(exclude_families) if exclude_families else "") \
        + ("_with_" + "_".join(extra_families) if extra_families else "") \
        + (f"_test{test_generation}" if test_generation else "")
    state = checkpoint.load(key) if resume else None
    if state:
        capture = load_capture(state["capture_id"])
        if progress:
            progress(f"resuming with capture {state['capture_id']}")
    else:
        dcfg = replace(DatasetConfig.preset(preset), exclude_families=tuple(exclude_families),
                       extra_families=tuple(extra_families), test_generation=int(test_generation))
        capture = run_capture(backend, MeasureConfig.preset(preset), dcfg, progress=progress)
        if resume:
            checkpoint.save(key, {"capture_id": capture.record["id"]})
    early = profile_verdict(capture.record["profile"])
    if early:
        checkpoint.clear(key)
        return unmodellable_report(capture, early)
    share = 1.0 - adaptive_mod.EXTRA_SHARE if adaptive else 1.0
    quick = preset == "quick"
    fitted = fit_clone(capture, budget_s=share * (budget_s - (time.monotonic() - t0)), quick=quick,
                       progress=progress, resume=resume, grade=grade)
    history = None
    if adaptive:
        # Adaptive experiments run on diagnostics only; the exam comes once,
        # after they have chosen the clone.
        cap = ensure_diagnostics(capture, backend, progress)
        fitted = replace(fitted, capture=cap)
        first = diagnose_fitted(fitted, progress)
        history = [adaptive_mod._entry(0, fitted, first)]
        if first["verdict"]["outcome"] != "pass":
            def refit(c, seconds, start):
                return fit_clone(c, budget_s=seconds, quick=quick, progress=progress, resume=resume, grade=grade,
                                 start=start)
            fitted, history = adaptive_mod.run_adaptive(
                fitted, first, backend, refit, lambda f: diagnose_fitted(f, progress),
                budget_s=budget_s - (time.monotonic() - t0), progress=progress, rounds=adaptive_mod.MAX_ROUNDS)
    used = time.monotonic() - t0
    report = examine(fitted, progress, adaptive=history,
                     budget={"budget_s": round(budget_s, 1), "used_s": round(used, 1),
                             "overrun_s": round(max(0.0, used - budget_s), 1)})
    for cid in {capture.record["id"], *(r["capture_id"] for r in history or [])}:
        checkpoint.clear(f"fit_{cid}")
    checkpoint.clear(key)
    return report


__all__ = ["Fitted", "examine", "fit_and_validate", "fit_clone", "load_capture", "run", "unmodellable_report"]
