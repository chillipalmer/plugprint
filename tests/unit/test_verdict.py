from lab.validate.run import decide, profile_verdict


def row(name, passed, core=False):
    return {"name": name, "value": 1.0, "limit": 0.5, "passed": passed, "core": core, "applicable": True}


BASE = {"deterministic": True, "time_invariant": True, "memory_seconds": 0.1, "block_size_dependent": False,
        "repeatability_floor_db": -400.0, "evidence": {}}


def test_pass_and_pass_with_limits():
    assert decide([row("esr_test", True, True), row("thd_db", True)], [1e-3], False)["outcome"] == "pass"
    v = decide([row("esr_test", True, True), row("thd_db", False)], [1e-3], False)
    assert v["outcome"] == "pass_with_limits" and "thd_db" in v["reasons"][0]


def test_fail_while_improving_and_unmodellable_when_stalled():
    rows = [row("esr_test", False, True)]
    assert decide(rows, [0.1, 0.05], True)["outcome"] == "fail"
    v = decide(rows, [0.1, 0.099, 0.098, 0.098], True)
    assert v["outcome"] == "unmodellable" and v["failing_property"]


def test_profile_verdicts_name_the_property():
    assert profile_verdict(BASE) is None
    assert profile_verdict({**BASE, "deterministic": False})["failing_property"] == "stochastic"
    assert profile_verdict({**BASE, "time_invariant": False})["failing_property"] == "time_varying"
    assert profile_verdict({**BASE, "memory_seconds": 3.0})["failing_property"] == "long_memory"
    assert profile_verdict({**BASE, "block_size_dependent": True})["failing_property"] == "block_size_dependent"
