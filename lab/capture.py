"""Run a full capture: measurement, behaviour profile and dataset, saved as records."""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import records
from .dataset import DatasetConfig, render_dataset
from .measure import MeasureConfig, Measurement, from_arrays, measure, pre_ring_start, to_arrays
from .render import RenderBackend
from .taxonomy import behaviour_profile


@dataclass
class Capture:
    record: dict
    measurement: Measurement


def run_capture(backend: RenderBackend, measure_cfg: MeasureConfig, dataset_cfg: DatasetConfig,
                progress=None) -> Capture:
    m = measure(backend, measure_cfg, progress=progress)
    profile = behaviour_profile(m)
    if profile["linear"]:
        # A linear clone is held to a tight error limit, so the fit must start
        # early enough to include any energy the target puts out before its
        # alignment point (pre-ringing). Nonlinear targets keep the alignment.
        early = pre_ring_start(m.sweeps[-18.0], m.align)
        if early != m.align:
            m.alignment = early
            m.checks["latency"]["alignment_samples"] = early
            for rec in m.experiments:
                rec["render"]["alignment_samples"] = early
            profile["latency_samples"] = early
    if m.headroom_ok and dataset_cfg.max_peak_dbfs < 6.0:
        dataset_cfg = replace(dataset_cfg, max_peak_dbfs=6.0)
    data = render_dataset(backend, dataset_cfg, m.align, progress=progress)

    exp_ids = []
    for rec in m.experiments:
        records.write_record(rec)
        exp_ids.append(rec["id"])
    for group in data["experiments"]:
        rec = {
            "schema": "plugprint.experiment/1", "id": records.new_id("exp"),
            "created_utc": records.utc_now(), "code_version": records.code_version(),
            "target": m.target, "purpose": f"dataset_{group['split']}",
            "render": {"sample_rate_hz": dataset_cfg.sample_rate, "block_size": dataset_cfg.block_size,
                       "mode": "offline", "channels_in": 1, "channels_out": 1,
                       "reported_latency_samples": m.reported_latency, "measured_latency_samples": m.latency,
                       "alignment_samples": m.align},
            "state": {"initial": "warmed", "reset_procedure": "new_instance", "warmup_seconds": dataset_cfg.warmup_s,
                      "preconditioning_signal": "pink_noise_-18"},
            "signals": group["signals"],
            "integrity": {"non_finite_samples": 0, "truncated": False,
                          "repeat_null_db": profile["repeatability_floor_db"]},
        }
        records.write_record(rec)
        exp_ids.append(rec["id"])

    sha = records.put_arrays(to_arrays(m))
    cap = {
        "schema": "plugprint.capture/1", "id": records.new_id("cap"), "created_utc": records.utc_now(),
        "code_version": records.code_version(), "target": m.target,
        "render": {"sample_rate_hz": measure_cfg.sample_rate, "block_size": measure_cfg.block_size, "mode": "offline",
                   "channels_in": 1, "channels_out": 1, "reported_latency_samples": m.reported_latency,
                   "measured_latency_samples": m.latency, "alignment_samples": m.align},
        "experiments": exp_ids,
        "profile": profile,
        "splits": data["splits"],
        "measurements": f"blobs/{sha[:2]}/{sha}.npz",
    }
    if dataset_cfg.exclude_families:
        cap["excluded_families"] = list(dataset_cfg.exclude_families)
    records.write_record(cap)
    return Capture(cap, m)


def load_capture(capture_id: str) -> Capture:
    rec = records.read_record("captures", capture_id)
    sha = rec["measurements"].rsplit("/", 1)[1][:-4]
    return Capture(rec, from_arrays(records.get_arrays(sha)))
