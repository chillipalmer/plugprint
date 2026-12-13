"""Absolute and relative grades, graded aspects, and the listening rule (M3 step 2)."""
import pytest

from lab.validate import listening
from lab.validate.grades import aspect_grades, grade, precision_db

OK = {"transparent": True}


def test_a_noisy_target_cannot_earn_an_absolute_grade_it_did_not_meet():
    g = grade(3e-3, -30.0, listening=OK)    # floor ESR 1e-3: relative limits raised to 4e-3
    assert g["esr_absolute"] == "functional"
    assert g["esr_relative"] == "reference"
    assert g["name"] == "functional" and g["relative"] == "reference"


def test_a_bit_identical_target_has_equal_grades():
    g = grade(5e-5, -400.0, listening=OK)
    assert g["name"] == g["relative"] == "transparent"
    assert g["capped_by_floor"] == []


def test_aspects_pull_the_headline_down():
    rows = [{"name": "harmonics_db", "value": 0.8, "limit": 1.0, "applicable": True, "passed": True},
            {"name": "phase_error_deg", "value": 0.1, "limit": 2.0, "applicable": True, "passed": True},
            {"name": "thd_db", "value": 5.0, "limit": 1.0, "applicable": False, "passed": False},
            {"name": "esr_test", "value": 1e-9, "limit": 1e-2, "applicable": True, "passed": True}]
    assert aspect_grades(rows) == {"harmonics_db": "close", "phase_error_deg": "reference"}
    g = grade(1e-7, None, rows=rows, listening=OK)
    assert g["esr_absolute"] == "reference" and g["name"] == "close"
    bad = rows + [{"name": "intermodulation_db", "value": 9.0, "limit": 2.0, "applicable": True}]
    assert grade(1e-7, None, rows=bad, listening=OK)["name"] is None


def test_transparent_and_reference_need_a_listening_record():
    for esr, tier in ((5e-5, "transparent"), (5e-6, "reference")):
        g = grade(esr, None)
        assert g["numeric"] == tier and g["name"] == "close" and g["awaiting_listening"] == tier
        told = {"transparent": False}
        assert grade(esr, None, listening=told)["name"] == "close"
        assert grade(esr, None, listening=OK)["name"] == tier
    assert grade(5e-4, None)["awaiting_listening"] is None


def test_precision_targets():
    assert precision_db(5e-7) == 60.0 and precision_db(5e-11) == 100.0 and precision_db(1e-5) is None


def test_listening_verdicts():
    assert listening.p_value(10, 8) == pytest.approx(56 / 1024)
    clip = lambda n, k, name="c": {"name": name, "trials": n, "correct": k}
    assert listening.judge([clip(16, 9, "a"), clip(16, 10, "b"), clip(20, 11, "c")])["transparent"]
    told = listening.judge([clip(16, 13, "a"), clip(16, 8, "b"), clip(16, 8, "c")])
    assert not told["transparent"] and told["clips"][0]["told_apart"]
    # 8 of 10 is not significant, but 10 trials are too few to count.
    few = listening.judge([clip(10, 8), clip(16, 8), clip(16, 8)])
    assert not few["transparent"] and "only 10 trials" in few["reasons"][0]
    assert not listening.judge([clip(16, 8), clip(16, 8)])["transparent"]
    with pytest.raises(ValueError):
        listening.judge([clip(5, 6)])


def test_listening_records_round_trip():
    assert listening.load("mdl_none") is None
    rec = listening.save("mdl_x", [{"name": n, "trials": 16, "correct": 8} for n in "abc"])
    assert rec["transparent"] and listening.load("mdl_x")["transparent"]


def test_a_failed_row_is_never_better_than_functional_and_says_why():
    from lab.validate.verdict import decide
    row = {"name": "dynamics_timing_rel", "value": 0.0909, "limit": 0.1, "passed": False, "core": False,
           "applicable": True, "note": "gain change error 0.543 dB", "failing": "step12 down gain"}
    assert aspect_grades([row]) == {"dynamics_timing_rel": "functional"}
    v = decide([row], [1e-3], False)
    assert v["outcome"] == "pass_with_limits"
    assert v["reasons"] == ["dynamics_timing_rel fails: gain change error 0.543 dB (step12 down gain)"]
