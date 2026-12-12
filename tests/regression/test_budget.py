"""The compute budget is a hard limit: no round starts without time for it."""
import pytest

from lab.package import load_package
from lab.pipeline import run


@pytest.mark.slow
def test_tiny_budget_stops_after_one_round(isolated_data_root):
    seen = []
    report = run("benchmark", "B06", preset="quick", budget_s=1.0, resume=False, progress=seen.append)
    fit = load_package(report["model_id"])[0]["config"]["fit"]
    assert fit["stop_reason"] in ("compute budget used", "dev ESR meets the threshold with margin")
    assert len(fit["dev_esr_history"]) == 1
    assert not any(m.startswith("round 2:") for m in seen)
    assert report["verdict"]["outcome"] in ("pass", "pass_with_limits", "budget_exhausted", "partially_modelled")


@pytest.mark.slow
def test_a_fit_overruns_its_budget_by_less_than_one_round(isolated_data_root):
    """A Wiener-Hammerstein round stops its starts, knot adaptation and
    corner trials at its time limit, not only its iterations."""
    from dataclasses import replace

    from lab.capture import run_capture
    from lab.dataset import DatasetConfig
    from lab.fit.refine import MIN_ROUND_S, refine
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=10.0, dev_s=5.0, test_s=5.0, diag_s=5.0)
    cap = run_capture(open_backend("benchmark", "B06"), MeasureConfig.preset("quick"), cfg)
    seen = []
    fit = refine(cap, budget_s=30.0, quick=True, resume=False, progress=seen.append)
    assert fit.seconds <= 30.0 + MIN_ROUND_S
    assert any("time limit reached" in m for m in seen)


def test_adaptive_rounds_never_get_more_than_is_left():
    from types import SimpleNamespace

    from lab import adaptive
    calls = []
    cap = SimpleNamespace(record={"id": "cap_x", "splits": {"train": [{"seconds": 600.0}]}, "profile": {}})
    first = SimpleNamespace(capture=cap, model=None)
    rep = {"model_id": "m", "verdict": {"outcome": "fail"}, "metrics": {"diag_esr": 1.0}, "checks": []}
    fit = lambda c, seconds, start: calls.append(seconds)
    best, history = adaptive.run_adaptive(first, rep, None, fit, lambda f: rep, budget_s=100.0)
    assert calls == [] and len(history) == 1      # 100 s over 3 rounds is under a minute each
