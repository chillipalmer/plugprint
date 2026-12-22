"""Run a full capture: measurement, behaviour profile and dataset, saved as records."""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import records
from .dataset import DatasetConfig, Integrity, exam_fingerprint, render_dataset, render_split
from .measure import MeasureConfig, Measurement, from_arrays, measure, pre_ring_start, to_arrays
from .render import RenderBackend
from .taxonomy import behaviour_profile


@dataclass
class Capture:
    record: dict
    measurement: Measurement


def run_capture(backend: RenderBackend, measure_cfg: MeasureConfig, dataset_cfg: DatasetConfig,
                progress=None, keep_peak: bool = False) -> Capture:
    """Measure a target and render its dataset. With `keep_peak` the dataset
    peak level stays as given (a settings grid renders every setting from the
    same signals) rather than rising to +6 dBFS when the target has headroom."""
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
    if m.headroom_ok and dataset_cfg.max_peak_dbfs < 6.0 and not keep_peak:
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
            "integrity": group["integrity"].record(profile["repeatability_floor_db"]),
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
    if dataset_cfg.extra_families:
        cap["extra_families"] = list(dataset_cfg.extra_families)
    if dataset_cfg.test_generation:
        cap["test_generation"] = int(dataset_cfg.test_generation)
    if m.target.get("kind") == "plugin":
        # Benchmarks are the same in every mode by construction; plugins may not be.
        from .consistency import check
        if progress:
            progress("render consistency: offline against real-time mode and other block sizes")
        cap["consistency"] = check(backend, fs=dataset_cfg.sample_rate, block=dataset_cfg.block_size)
    records.write_record(cap)
    return Capture(cap, m)


def load_capture(capture_id: str) -> Capture:
    rec = records.read_record("captures", capture_id)
    sha = rec["measurements"].rsplit("/", 1)[1][:-4]
    return Capture(rec, from_arrays(records.get_arrays(sha)))


def dataset_config_for(capture: Capture) -> DatasetConfig:
    """The dataset settings a capture was rendered with, read back from its
    splits, so more material can be rendered to match."""
    rec = capture.record
    fs = int(rec["render"]["sample_rate_hz"])
    dev = rec["splits"]["dev"]
    warm = int(dev[0].get("warmup", fs)) / fs if dev else 1.0
    segment = float(dev[0]["seconds"]) - warm if dev else 10.0
    length = lambda split: sum(float(i["seconds"]) - int(i.get("warmup", 0)) / fs for i in rec["splits"].get(split, []))
    test_s = length("test") or 120.0
    return DatasetConfig(train_s=length("train"), dev_s=length("dev"), test_s=test_s,
                         diag_s=length("diag") or max(segment, round(test_s / 2 / segment) * segment),
                         segment_s=segment, warmup_s=warm, sample_rate=fs, block_size=int(rec["render"]["block_size"]),
                         max_peak_dbfs=6.0 if rec["profile"].get("headroom_ok") else 0.0,
                         exclude_families=tuple(rec.get("excluded_families", ())),
                         extra_families=tuple(rec.get("extra_families", ())))


def new_test_split(capture: Capture, backend: RenderBackend, progress=None, generation: int | None = None) -> Capture:
    """A copy of the capture with a newly rendered test split (the next
    generation, or `generation`: same generators, new seeds), for an exam
    that no earlier development step can have seen. Everything else is kept.
    A settings grid renders one generation for every setting, so all its
    settings keep sharing their test signals."""
    rec = capture.record
    gen = int(rec.get("test_generation", 0)) + 1 if generation is None else int(generation)
    if gen <= int(rec.get("test_generation", 0)):
        raise ValueError(f"test generation {gen} is not newer than the capture's ({rec.get('test_generation', 0)})")
    cfg = dataset_config_for(capture)
    integ = Integrity()
    items, sigs = render_split(backend, cfg, int(rec["render"]["alignment_samples"]), "test", generation=gen,
                               progress=progress, integrity=integ)
    exp = {
        "schema": "plugprint.experiment/1", "id": records.new_id("exp"), "created_utc": records.utc_now(),
        "code_version": records.code_version(), "target": rec["target"], "purpose": f"dataset_test_gen{gen}",
        "render": {**rec["render"]},
        "state": {"initial": "warmed", "reset_procedure": "new_instance", "warmup_seconds": cfg.warmup_s,
                  "preconditioning_signal": "pink_noise_-18"},
        "signals": sigs,
        "integrity": integ.record(rec["profile"]["repeatability_floor_db"]),
    }
    records.write_record(exp)
    splits = {k: list(v) for k, v in rec["splits"].items()}
    splits["test"] = items
    new = {**rec, "id": records.new_id("cap"), "created_utc": records.utc_now(),
           "code_version": records.code_version(), "experiments": list(rec["experiments"]) + [exp["id"]],
           "splits": splits, "test_generation": gen,
           "parent_test": {"generation": gen - 1, "fingerprint": exam_fingerprint(rec["splits"])},
           "parent_capture": rec.get("parent_capture", rec["id"])}
    records.write_record(new)
    return Capture(new, capture.measurement)
