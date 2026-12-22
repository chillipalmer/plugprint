"""The final exam stays independent of development (M3 step 1).

Train fits, dev picks, the diagnostic split and measurement steer adaptive
experiments, and the test split is opened once, by the exam, for a frozen
model. These tests check that nothing before the exam can read the test
split or the exam's results."""
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lab import adaptive, records
from lab.dataset import DatasetConfig, DatasetView, SplitLocked, plan, exam_fingerprint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_boundaries as cb  # noqa: E402


def test_each_purpose_opens_only_its_splits():
    splits = {k: [] for k in ("train", "dev", "diag", "test")}
    fit, diag, exam = (DatasetView(splits, p) for p in ("fit", "diagnose", "exam"))
    for split in ("diag", "test"):
        with pytest.raises(SplitLocked):
            fit.pairs(split)
    with pytest.raises(SplitLocked):
        diag.pairs("test")
    assert diag.pairs("diag") == [] and exam.pairs("test") == []
    with pytest.raises(ValueError):
        DatasetView(splits, "validate")


def test_diagnostic_and_new_test_material_share_no_seeds_with_the_test_split():
    cfg = DatasetConfig.preset("quick")
    seeds = lambda sigs: {s.seed for s in sigs if s.seed is not None}
    test, diag, gen1 = plan("test", cfg), plan("diag", cfg), plan("test", cfg, generation=1)
    assert seeds(test) and not seeds(test) & seeds(diag)
    assert not seeds(gen1) & (seeds(test) | seeds(diag) | seeds(plan("train", cfg)) | seeds(plan("dev", cfg)))
    assert [s.id for s in gen1] == [s.id for s in test]          # same generators, new seeds
    with pytest.raises(ValueError):
        plan("dev", cfg, generation=1)


def test_fingerprint_follows_the_test_audio():
    a = {"test": [{"input": "blobs/aa/1.wav", "output": "blobs/bb/2.wav"}], "dev": []}
    b = {"test": [{"input": "blobs/aa/1.wav", "output": "blobs/bb/3.wav"}], "dev": []}
    assert exam_fingerprint(a) != exam_fingerprint(b)
    assert exam_fingerprint(a) == exam_fingerprint({**a, "dev": [{"input": "x", "output": "y"}]})


def test_development_code_does_not_load_the_exam():
    code = ("import sys; import lab.adaptive, lab.diagnose, lab.fit.refine; "
            "sys.exit(1 if 'lab.validate.run' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_boundary_check_catches_exam_imports_and_exam_views(tmp_path):
    def write(rel, text):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    write("lab/fit/a.py", "from ..validate.run import validate\n")
    write("lab/adaptive.py", "from lab.validate import run\n")
    write("lab/diagnose.py", "from .validate.verdict import decide\n")      # allowed
    write("lab/other.py", "from .dataset import DatasetView\nv = DatasetView({}, 'exam')\n")
    write("lab/fit/grid_fit.py", "from ..grid import GridView\nv = GridView([], purpose='exam')\n")
    write("lab/validate/run.py", "from ..dataset import DatasetView\nv = DatasetView({}, 'exam')\n")
    problems = cb.check_exam(tmp_path)
    assert len(problems) == 4, problems
    assert cb.check_exam() == []


def _diag(outcome, esr, mid="mdl_x"):
    return {"id": f"diag_{mid}", "model_id": mid, "verdict": {"outcome": outcome},
            "metrics": {"diag_esr": esr}, "checks": []}


def test_rounds_are_ranked_by_diagnostics_only():
    assert adaptive.better(_diag("pass", 1e-2), _diag("pass_with_limits", 1e-6))
    assert adaptive.better(_diag("fail", 1e-3), _diag("fail", 1e-2))
    assert not adaptive.better(_diag("fail", 1e-2), _diag("fail", 1e-2))
    exam = {"id": "rep_x", "verdict": {"outcome": "pass"}, "metrics": {"test_esr": 1e-9}}
    with pytest.raises(ValueError):
        adaptive.better(exam, _diag("fail", 1e-2))


def test_adaptive_run_never_reads_the_test_split_before_the_exam(monkeypatch):
    """A whole adaptive run with the test audio trapped: any read of it
    before the exam starts fails the test. The diagnostic verdict is forced
    to fail so a probe round really runs."""
    from lab import pipeline
    from lab.measure import MeasureConfig

    tiny = replace(DatasetConfig.preset("quick"), train_s=10.0, dev_s=5.0, test_s=5.0, diag_s=5.0)
    monkeypatch.setattr(pipeline.DatasetConfig, "preset", classmethod(lambda cls, name: tiny))
    monkeypatch.setattr(adaptive, "MAX_ROUNDS", 1)
    monkeypatch.setattr(adaptive, "EXTRA_SHARE", 1.0)

    state = {"exam": False, "test": set(), "reads": []}
    real_get = records.get_audio

    def guarded(sha):
        if sha in state["test"] and not state["exam"]:
            state["reads"].append(sha)
            raise AssertionError("test audio read before the exam")
        return real_get(sha)
    monkeypatch.setattr(records, "get_audio", guarded)

    real_ensure = pipeline.ensure_diagnostics

    def ensure(capture, backend, progress=None):
        state["test"] |= {i[k].rsplit("/", 1)[1][:-4] for i in capture.record["splits"]["test"]
                          for k in ("input", "output")}
        return real_ensure(capture, backend, progress)
    monkeypatch.setattr(pipeline, "ensure_diagnostics", ensure)

    real_diag = pipeline.diagnose_fitted

    def failing_diag(fitted, progress=None):
        rep = real_diag(fitted, progress)
        return {**rep, "verdict": {**rep["verdict"], "outcome": "fail"}}
    monkeypatch.setattr(pipeline, "diagnose_fitted", failing_diag)

    real_examine = pipeline.examine

    def examine(fitted, progress=None, **kw):
        state["exam"] = True
        return real_examine(fitted, progress, **kw)
    monkeypatch.setattr(pipeline, "examine", examine)

    rep = pipeline.run("benchmark", "B03", preset="quick", budget_s=600.0, adaptive=True, resume=False)
    assert state["test"] and not state["reads"]
    rounds = rep["metrics"]["adaptive"]
    assert [r["round"] for r in rounds] == [0, 1] and rounds[1]["probes"] > 0
    assert all("test_esr" not in r for r in rounds)
    assert rep["metrics"]["exam"]["reused"] is False


def test_a_reused_test_split_gives_a_provisional_grade_until_a_new_generation():
    from lab import pipeline
    from lab.capture import new_test_split, run_capture
    from lab.measure import MeasureConfig
    from lab.render import open_backend

    backend = open_backend("benchmark", "B03")
    cfg = replace(DatasetConfig.preset("quick"), train_s=10.0, dev_s=5.0, test_s=5.0, diag_s=5.0)
    cap = run_capture(backend, MeasureConfig.preset("quick"), cfg)
    first = pipeline.examine(pipeline.fit_clone(cap, budget_s=120.0, quick=True, resume=False))
    assert first["metrics"]["exam"]["reused"] is False
    # Development goes on after the exam: a second model on the same test split.
    second = pipeline.examine(pipeline.fit_clone(cap, budget_s=120.0, quick=True, resume=False))
    ex = second["metrics"]["exam"]
    assert ex["reused"] and ex["earlier_models"] == [first["model_id"]]
    assert second["metrics"]["grade"].get("provisional") is True
    assert any("provisional" in t for t in second["verdict"]["limitations"])
    # A new test generation examines it independently; nothing else changes.
    fresh = new_test_split(cap, backend)
    assert fresh.record["test_generation"] == 1
    assert fresh.record["parent_test"]["fingerprint"] == ex["test_fingerprint"]
    for split in ("train", "dev"):
        assert fresh.record["splits"][split] == cap.record["splits"][split]
    assert fresh.record["splits"]["test"] != cap.record["splits"]["test"]
    from lab.package import load_package
    man, model = load_package(second["model_id"])
    third = pipeline.validate(fresh, man, model, fit_history=[], budget_exhausted=False)
    assert third["metrics"]["exam"]["reused"] is False and third["metrics"]["exam"]["test_generation"] == 1
    assert "provisional" not in third["metrics"]["grade"]


def test_a_capture_can_start_on_a_later_test_generation():
    from lab.capture import run_capture
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=10.0, dev_s=5.0, test_s=5.0, diag_s=5.0)
    backend = open_backend("benchmark", "B03")
    a = run_capture(backend, MeasureConfig.preset("quick"), cfg)
    b = run_capture(backend, MeasureConfig.preset("quick"), replace(cfg, test_generation=2))
    assert b.record["test_generation"] == 2 and "test_generation" not in a.record
    for split in ("train", "dev", "diag"):
        assert a.record["splits"][split] == b.record["splits"][split]
    assert exam_fingerprint(a.record["splits"]) != exam_fingerprint(b.record["splits"])
