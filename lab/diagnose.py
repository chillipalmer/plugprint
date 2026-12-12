"""Diagnostics for adaptive experiments, kept apart from the final exam.

Adaptive experiments need to know where a clone misses and which round did
best. They must not learn that from the test split or from the exam's own
measurement, or the exam stops being independent. So they get their own
material:

* the diagnostic split (lab.dataset, "diag"): held-out generators with
  their own seeds, scored for ESR;
* a diagnostic measurement of the target on a grid offset from the exam's:
  tones a sixth of an octave and levels 3 dB away from the exam's, with
  their own transfer, intermodulation and dynamics settings.

This module may not import lab.validate.run (tools/check_boundaries.py).
"""
from __future__ import annotations

import math
from dataclasses import replace

from . import records
from .capture import Capture, dataset_config_for
from .dataset import DatasetView, Integrity, render_split
from .measure import MeasureConfig, Measurement, from_arrays, measure, to_arrays
from .render import RenderBackend
from .validate.backend import ModelBackend
from .validate.compare import compare
from .validate.thresholds import CLONE
from .validate.verdict import decide, split_esr

#: tone grid offset from the exam's (in octaves and dB)
FREQ_OFFSET_OCT = 1.0 / 6.0
LEVEL_OFFSET_DB = -3.0


def diagnostic_config(cfg: MeasureConfig) -> MeasureConfig:
    """The exam's measurement plan moved onto an offset grid."""
    nyq = 0.43 * cfg.sample_rate
    freqs = tuple(f * 2 ** FREQ_OFFSET_OCT for f in cfg.freqs if f * 2 ** FREQ_OFFSET_OCT < nyq)
    shift = lambda lv: tuple(float(v + LEVEL_OFFSET_DB) for v in lv)
    return replace(cfg, freqs=freqs, levels=shift(cfg.levels), sweep_levels=shift(cfg.sweep_levels),
                   imd_levels=shift(cfg.imd_levels), transfer_freq=cfg.transfer_freq * 2 ** FREQ_OFFSET_OCT,
                   dyn_freq=cfg.dyn_freq * 2 ** FREQ_OFFSET_OCT, repeats=2, rate_and_block_checks=False)


def has_diagnostics(capture: Capture) -> bool:
    rec = capture.record
    return bool(rec["splits"].get("diag")) and bool(rec.get("diag_measurements"))


def ensure_diagnostics(capture: Capture, backend: RenderBackend, progress=None) -> Capture:
    """The capture with a diagnostic split and diagnostic measurement,
    rendering whichever is missing. The test split is left as it is."""
    if has_diagnostics(capture):
        return capture
    say = progress or (lambda m: None)
    rec = capture.record
    splits = {k: list(v) for k, v in rec["splits"].items()}
    new = {**rec}
    if not splits.get("diag"):
        say("diagnostic split")
        cfg = dataset_config_for(capture)
        integ = Integrity()
        items, sigs = render_split(backend, cfg, int(rec["render"]["alignment_samples"]), "diag", progress=say,
                                   integrity=integ)
        splits["diag"] = items
        exp = {
            "schema": "plugprint.experiment/1", "id": records.new_id("exp"), "created_utc": records.utc_now(),
            "code_version": records.code_version(), "target": rec["target"], "purpose": "dataset_diag",
            "render": {**rec["render"]},
            "state": {"initial": "warmed", "reset_procedure": "new_instance", "warmup_seconds": cfg.warmup_s,
                      "preconditioning_signal": "pink_noise_-18"},
            "signals": sigs,
            "integrity": integ.record(rec["profile"]["repeatability_floor_db"]),
        }
        records.write_record(exp)
        new["experiments"] = list(rec["experiments"]) + [exp["id"]]
    if not rec.get("diag_measurements"):
        say("diagnostic measurement")
        dm = measure(backend, diagnostic_config(capture.measurement.config), progress=say)
        sha = records.put_arrays(to_arrays(dm))
        new["diag_measurements"] = f"blobs/{sha[:2]}/{sha}.npz"
    new.update({"id": records.new_id("cap"), "created_utc": records.utc_now(),
                "code_version": records.code_version(), "splits": splits,
                "parent_capture": rec.get("parent_capture", rec["id"])})
    if new["splits"]["test"] != rec["splits"]["test"]:
        raise RuntimeError("the test split must not change")
    records.write_record(new)
    return Capture(new, capture.measurement)


def diagnostic_measurement(capture: Capture) -> Measurement:
    sha = capture.record["diag_measurements"].rsplit("/", 1)[1][:-4]
    return from_arrays(records.get_arrays(sha))


def diagnose(capture: Capture, manifest: dict, model, *, fit_history: list[float], budget_exhausted: bool,
             stalled: bool = False, aliasing_mode: str = "authentic", target: Measurement | None = None,
             progress=None) -> dict:
    """A diagnostic report for one fitted model: ESR on the diagnostic split
    and the clone measured on the diagnostic grid, compared row by row with
    the target's, with a verdict from those rows. Shaped like an exam report
    (verdict, metrics, checks) but never written as one and never graded."""
    say = progress or (lambda m: None)
    prof = capture.record["profile"]
    family = "linear" if prof["linear"] else "nonlinear"
    target = target or diagnostic_measurement(capture)
    view = DatasetView(capture.record["splits"], "diagnose")
    say("diagnostic split")
    diag_esr, per_segment = split_esr(model, view, "diag", model.latency)
    limit = CLONE["esr"][family]
    rows = [{"name": "esr_diag", "value": diag_esr, "limit": limit, "passed": diag_esr <= limit, "core": True,
             "applicable": True, "note": f"{10 * math.log10(max(diag_esr, 1e-30)):.1f} dB over "
                                         f"{len(per_segment)} diagnostic segments"}]
    say("diagnostic clone measurement")
    from .package import load_package
    backend = ModelBackend(lambda: load_package(manifest["id"])[1], manifest["latency_samples"], manifest.get("extra_delay_samples", 0),
                           capture.record["target"]["ref"], capture.record["target"]["provenance"])
    clone = measure(backend, replace(target.config, repeats=1, rate_and_block_checks=False))
    rows += compare(target, clone, prof, family, aliasing_mode)
    verdict = decide(rows, fit_history, budget_exhausted, stalled)
    return {"id": f"diag_{manifest['id']}", "model_id": manifest["id"], "capture_id": capture.record["id"],
            "verdict": verdict, "metrics": {"diag_esr": diag_esr, "diag_esr_per_segment": per_segment},
            "checks": rows}
