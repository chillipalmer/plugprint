"""Clone fidelity, end to end: capture, fit, package, validate.

The fast suite covers the linear benchmarks and both negative controls with the
quick preset. `pytest -m slow` runs every benchmark and checks each verdict
against the registry: this is the M1a exit gate.
"""
import pytest

from benchmarks import api, truth
from lab.pipeline import run

FAST = ["B01", "B02", "B03", "B04", "B05", "N01", "N02"]
SLOW = [r for r in api.available() if r not in FAST]


def check(report, ref):
    t = truth.info(ref)
    v = report["verdict"]
    assert v["outcome"] in t["verdict"], (v["outcome"], v["reasons"])
    if "failing_property" in t:
        assert v["failing_property"] == t["failing_property"]
    for row in report["checks"]:
        if row["applicable"] and row["core"]:
            assert row["passed"] or v["outcome"] != "pass", row


@pytest.mark.parametrize("ref", FAST)
def test_fast_targets(ref):
    check(run("benchmark", ref, preset="quick"), ref)


@pytest.mark.slow
@pytest.mark.parametrize("ref", SLOW)
def test_nonlinear_targets(ref):
    check(run("benchmark", ref, preset="full"), ref)
