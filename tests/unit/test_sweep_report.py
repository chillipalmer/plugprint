"""Failure tags from a run's sweep entry, report and capture."""
from lab.sweep_report import tags_for


def _rep(outcome="pass_with_limits", prop=None, failing=()):
    return {"verdict": {"outcome": outcome, "failing_property": prop},
            "checks": [{"name": n, "applicable": True, "passed": False} for n in failing]
            + [{"name": "esr_test", "applicable": True, "passed": True}]}


def test_tags_from_failing_rows_and_consistency():
    cap = {"consistency": {"rows": [{"name": "mode_realtime", "applicable": True, "passed": False},
                                    {"name": "block_small", "applicable": True, "passed": True}]}}
    rep = _rep(failing=["harmonics_db", "thd_db", "aliasing_match_db", "intermodulation_db", "odd_row"])
    assert tags_for({"status": "done"}, rep, cap) == ["harmonics", "aliasing", "imd", "odd_row", "mode dependent"]


def test_tags_from_verdicts_and_sweep_status():
    assert tags_for({"status": "done"}, _rep("unmodellable", "time_varying"), None) == ["modulation"]
    assert tags_for({"status": "done"}, _rep("budget_exhausted", failing=["esr_test"]), None) == \
        ["budget", "overall error"]
    assert tags_for({"status": "failed"}, None, None) == ["host failure"]
    assert tags_for({"status": "timed_out"}, None, None) == ["timed out"]
