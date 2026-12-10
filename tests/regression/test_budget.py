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
