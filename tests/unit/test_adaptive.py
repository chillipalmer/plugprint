from dataclasses import replace

import numpy as np
import pytest

from lab import adaptive, records
from lab.capture import load_capture, run_capture
from lab.dataset import DatasetConfig, DatasetView, plan
from lab.measure import MeasureConfig
from lab.render import open_backend


def _report(rows, outcome="pass_with_limits", esr=1e-3):
    return {"id": "rep_x", "model_id": "mdl_x", "verdict": {"outcome": outcome},
            "metrics": {"test_esr": esr}, "checks": rows}


def _row(name, conditions=None, failing="somewhere"):
    r = {"name": name, "value": 1.0, "limit": 0.5, "passed": False, "core": False, "failing": failing}
    if conditions is not None:
        r["conditions"] = conditions
    return r


def test_exclude_families_leaves_train_and_dev_without_them():
    cfg = replace(DatasetConfig.preset("quick"), exclude_families=("tone_walk",))
    for split in ("train", "dev"):
        assert all(not s.id.endswith("tone_walk") for s in plan(split, cfg))
    assert [s.id for s in plan("test", cfg)] == [s.id for s in plan("test", DatasetConfig.preset("quick"))]
    with pytest.raises(ValueError):
        plan("train", replace(cfg, exclude_families=("no_such_family",)))


def test_design_aims_each_failing_row_and_keeps_to_the_allowance():
    rep = _report([
        _row("harmonics_db", [[50.0, -6.0], [100.0, 0.0], [200.0, 6.0]]),
        _row("intermodulation_db", [["60+7000", 0.0]]),
        _row("dynamics_timing_rel"),
        _row("aliasing_match_db", [[20200.0, 0.0]]),
        {"name": "esr_test", "value": 0.0, "limit": 1.0, "passed": True, "core": True},
    ])
    probes = adaptive.design(rep, ["dev_002_music_a"], 1, seconds=50.0, headroom=True)
    rows = {why["row"] for _, why in probes}
    assert rows == {"harmonics_db", "intermodulation_db", "dynamics_timing_rel", "aliasing_match_db", "dev_esr"}
    used = sum(len(s.samples) / 48000 + adaptive.WARMUP_S for s, _ in probes)
    assert used <= 50.0
    assert all(s.split == "train" and s.id.startswith("probe1_") for s, _ in probes)
    assert len({s.id for s, _ in probes}) == len(probes)
    peaks = [float(np.max(np.abs(s.samples))) for s, _ in probes]
    assert max(peaks) <= 10 ** (6.05 / 20)
    # Without headroom no probe goes above full scale.
    quiet = adaptive.design(rep, [], 1, seconds=40.0, headroom=False)
    assert max(float(np.max(np.abs(s.samples))) for s, _ in quiet) <= 10 ** (0.05 / 20)


def test_design_with_nothing_failing_designs_nothing():
    assert adaptive.design(_report([]), [], 1, 30.0, True) == []


def test_better_prefers_outcome_then_test_esr():
    assert adaptive.better(_report([], "pass", 1e-2), _report([], "pass_with_limits", 1e-6))
    assert adaptive.better(_report([], "fail", 1e-3), _report([], "fail", 1e-2))
    assert not adaptive.better(_report([], "fail", 1e-2), _report([], "fail", 1e-2))


@pytest.mark.slow
def test_probes_go_to_training_only_and_are_recorded():
    backend = open_backend("benchmark", "B08")
    cfg = replace(DatasetConfig.preset("quick"), train_s=10.0, dev_s=5.0, test_s=5.0)
    cap = run_capture(backend, MeasureConfig.preset("quick"), cfg)
    rep = _report([_row("thd_db", [[100.0, -6.0]])])
    probes = adaptive.design(rep, [], 1, seconds=12.0, headroom=False)
    new = adaptive.add_probes(cap, backend, probes)
    again = load_capture(new.record["id"])
    old, rec = cap.record, again.record
    assert rec["splits"]["test"] == old["splits"]["test"]
    assert rec["splits"]["dev"] == old["splits"]["dev"]
    assert rec["splits"]["train"][:len(old["splits"]["train"])] == old["splits"]["train"]
    added = rec["splits"]["train"][len(old["splits"]["train"]):]
    assert [i["signal_id"] for i in added] == [p["signal_id"] for p in rec["probes"]] == [s.id for s, _ in probes]
    assert rec["parent_capture"] == old["id"]
    assert rec["measurements"] == old["measurements"]
    exp = records.read_record("experiments", rec["experiments"][-1])
    assert exp["purpose"] == "adaptive_probes" and len(exp["signals"]) == len(probes)
    # The probe outputs line up with the inputs the same way the dataset does.
    x, y, warm = DatasetView(rec["splits"], "fit").pairs("train")[-1]
    assert len(x) == len(y) and warm == int(adaptive.WARMUP_S * 48000)


def test_chunks_always_take_probe_windows():
    from lab.fit.data import Pairs, chunks
    fs, n = 1000, 1000
    quiet = [(np.full(20 * n, 0.01), np.zeros(20 * n), n) for _ in range(4)]
    probe = (np.concatenate([np.zeros(n), np.full(n // 2, 0.001)]), np.zeros(n + n // 2), n)
    plain = chunks(Pairs(quiet + [probe]), 9.0, 1.0, 10, fs, seed=0)
    marked = chunks(Pairs(quiet + [probe], probes=[4]), 9.0, 1.0, 10, fs, seed=0)
    is_probe = lambda c: np.isclose(np.max(np.abs(c[0][-n:])), 0.001)
    assert len(marked) == len(plain) == 9
    assert any(is_probe(c) for c in marked)
    assert all(len(c[0]) == n + 10 for c in marked)


@pytest.mark.slow
def test_wh_warm_start_continues_from_the_model():
    from lab.fit.data import dev_esr
    from lab.fit.wh import WHConfig, fit_wh
    fs = 48000
    rng = np.random.default_rng(3)
    x = 0.5 * rng.standard_normal(fs)
    y = np.tanh(2.0 * np.convolve(x, [0.6, 0.3, 0.1])[:fs]) * 0.5
    pairs = [(x, y, 4096)]
    cfg = WHConfig(branches=1, coefs=24, a_taps=32, b_taps=64, fit_seconds=2.0, chunk_s=0.5, iterations=5,
                   oversampling=2, init="wiener")
    said = []
    cold = fit_wh(pairs, fs, cfg)
    warm = fit_wh(pairs, fs, cfg, start=cold, progress=said.append)
    assert said[0].startswith("wh warm start")
    assert not any(m.startswith("wh start") for m in said)
    assert dev_esr(warm, pairs) <= 1.05 * dev_esr(cold, pairs)
