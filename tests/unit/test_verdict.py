import pytest

from lab.validate.run import decide, profile_verdict


def row(name, passed, core=False):
    return {"name": name, "value": 1.0, "limit": 0.5, "passed": passed, "core": core, "applicable": True}


BASE = {"deterministic": True, "time_invariant": True, "memory_seconds": 0.1, "block_size_dependent": False,
        "repeatability_floor_db": -400.0, "evidence": {}}


def test_pass_and_pass_with_limits():
    assert decide([row("esr_test", True, True), row("thd_db", True)], [1e-3], False)["outcome"] == "pass"
    v = decide([row("esr_test", True, True), row("thd_db", False)], [1e-3], False)
    assert v["outcome"] == "pass_with_limits" and "thd_db" in v["reasons"][0]


def test_failed_core_rows_say_how_fitting_ended():
    rows = [row("esr_test", False, True)]
    assert decide(rows, [0.1, 0.05], False)["outcome"] == "fail"
    assert decide(rows, [0.1, 0.05], True)["outcome"] == "budget_exhausted"
    v = decide(rows, [0.1, 0.099, 0.098, 0.098], False, stalled=True)
    assert v["outcome"] == "inconclusive" and "stopped improving" in v["reasons"][-1]


def test_partially_modelled_when_only_some_segments_miss():
    esr = {**row("esr_test", False, True), "limit": 1e-2}
    segs = [(1e-4, -30.0), (2e-3, -18.0), (0.2, -3.0)]
    v = decide([esr, row("stability", True, True)], [0.1, 0.1, 0.1, 0.1], False, stalled=True, segments=segs)
    assert v["outcome"] == "partially_modelled" and "2 of 3" in v["reasons"][1]
    # Every segment failing, or another core row failing, is not partial.
    assert decide([esr], [0.1], True, segments=[(0.2, -3.0), (0.3, -6.0)])["outcome"] == "budget_exhausted"
    assert decide([esr, row("stability", False, True)], [0.1], True, segments=segs)["outcome"] == "budget_exhausted"


def test_profile_verdicts_name_the_property():
    assert profile_verdict(BASE) is None
    assert profile_verdict({**BASE, "deterministic": False})["failing_property"] == "stochastic"
    assert profile_verdict({**BASE, "time_invariant": False})["failing_property"] == "time_varying"
    assert profile_verdict({**BASE, "memory": "short", "memory_seconds": 3.0})["failing_property"] == "long_memory"
    # a level-dependent target's slow recovery is carried by its model's state
    assert profile_verdict({**BASE, "memory": "long", "memory_seconds": 8.0}) is None
    assert profile_verdict({**BASE, "memory": "long", "memory_seconds": 31.0})["failing_property"] == "long_memory"
    assert profile_verdict({**BASE, "block_size_dependent": True})["failing_property"] == "block_size_dependent"


def test_grades_follow_the_test_esr():
    from lab.validate.grades import grade
    assert grade(5e-6, None)["numeric"] == "reference"
    assert grade(5e-4, -400.0)["name"] == "close"
    assert grade(2e-2, None)["name"] is None


def test_grade_limits_are_raised_by_a_noisy_floor():
    from lab.validate.grades import grade, limit
    g = grade(3e-5, -50.0)            # floor ESR 1e-5, so nothing stricter than 4e-5
    assert g["relative_limits"]["reference"] == pytest.approx(4e-5)
    assert g["limits"]["reference"] == 1e-5
    assert g["capped_by_floor"] == ["reference"]
    assert g["numeric_relative"] == "reference" and g["numeric"] == "transparent"
    assert limit("transparent", -50.0) == 1e-4
    with pytest.raises(ValueError):
        limit("perfect", None)
