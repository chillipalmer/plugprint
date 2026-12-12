"""Integrity blocks report what the renders did (M3 step 3)."""
from dataclasses import replace

import numpy as np
import pytest

from lab import adaptive, records
from lab.capture import load_capture, run_capture
from lab.dataset import DatasetConfig, RenderIntegrityError
from lab.measure import MeasureConfig
from lab.render import open_backend

TINY = replace(DatasetConfig.preset("quick"), train_s=10.0, dev_s=5.0, test_s=5.0, diag_s=5.0)


def _capture():
    backend = open_backend("benchmark", "B03")
    return backend, run_capture(backend, MeasureConfig.preset("quick"), TINY)


def test_dataset_experiments_carry_measured_integrity():
    _, cap = _capture()
    exps = [records.read_record("experiments", e) for e in cap.record["experiments"]]
    data = [e for e in exps if e["purpose"].startswith("dataset_")]
    assert {e["purpose"] for e in data} == {"dataset_train", "dataset_dev", "dataset_diag", "dataset_test"}
    for e in data:
        ig = e["integrity"]
        assert ig["non_finite_samples"] == 0 and ig["truncated"] is False
        assert ig["peak_output_dbfs"] is not None and ig["peak_output_dbfs"] < 0.5
        assert ig["repeat_null_source"] == "capture_floor"


def test_a_broken_probe_render_is_recorded_and_left_out_of_training(monkeypatch):
    backend, cap = _capture()
    rep = {"checks": [], "verdict": {"outcome": "fail"}}
    probes = adaptive.design(rep, ["dev_000_noise_gauss"], 1, seconds=12.0, headroom=False)
    assert len(probes) >= 2
    real = adaptive.render
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        res = real(*a, **k)
        if calls["n"] == 3:                     # the second probe (the first is rendered twice)
            res.output[100:110] = np.nan
            res.non_finite = 10
        return res
    monkeypatch.setattr(adaptive, "render", flaky)
    new = adaptive.add_probes(cap, backend, probes)
    added = [p["signal_id"] for p in load_capture(new.record["id"]).record["probes"]]
    bad = probes[1][0].id
    assert bad not in added and len(added) == len(probes) - 1
    ig = records.read_record("experiments", new.record["experiments"][-1])["integrity"]
    assert ig["non_finite_samples"] == 10 and ig["dropped_signals"] == [bad]
    assert ig["repeat_null_source"] == "measured" and ig["repeat_null_db"] <= -300.0


def test_a_broken_dataset_render_stops_the_capture(monkeypatch):
    import lab.dataset as ds
    real = ds.render

    def broken(*a, **k):
        res = real(*a, **k)
        res.truncated = True
        return res
    monkeypatch.setattr(ds, "render", broken)
    with pytest.raises(RenderIntegrityError):
        run_capture(open_backend("benchmark", "B03"), MeasureConfig.preset("quick"), TINY)
