"""Lab accuracy against benchmark ground truth (M1a exit gate, first table).

The fast suite runs the quick measurement preset; `pytest -m slow` repeats the
same checks with the full protocol.
"""
import math

import numpy as np
import pytest

from benchmarks import api, truth
from lab.analysis import core as A
from lab.measure import MeasureConfig, measure
from lab.render import open_backend
from lab.taxonomy import behaviour_profile

LIMITS = {"magnitude_db": 0.02, "phase_deg": 0.2, "harmonic_db": 0.1, "harmonic_floor_dbc": -100.0,
          "repeat_null_db": -120.0}
ALL = api.available()
_cache: dict = {}


def measured(ref, preset):
    if (ref, preset) not in _cache:
        m = measure(open_backend("benchmark", ref), MeasureConfig.preset(preset))
        _cache[(ref, preset)] = (m, behaviour_profile(m))
    return _cache[(ref, preset)]


PRESETS = [pytest.param("quick"), pytest.param("full", marks=pytest.mark.slow)]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("ref", [r for r in ALL if truth.info(r)["latency"] is not None and truth.info(r)["deterministic"]])
def test_latency_exact(ref, preset):
    """Onset is exact, and delay beyond what the target reports is kept as the
    effect's own (B02 reports nothing for its 37 samples)."""
    m, _ = measured(ref, preset)
    true = truth.info(ref)["latency"]
    assert m.latency == true
    assert m.effect_delay == true - int(m.reported_latency or 0)
    assert int(m.reported_latency or 0) <= m.align <= true


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("ref", ["B01", "B02", "B03", "B04", "B05"])
def test_linear_response_matches_analytic(ref, preset):
    m, _ = measured(ref, preset)
    fs = m.config.sample_rate
    grid = np.array(m.config.freqs)
    want = truth.frequency_response(ref, grid) * np.exp(2j * np.pi * grid * m.latency / fs)
    for level, h in m.sweeps.items():
        got = A.response(h, grid, fs, m.latency)
        assert np.max(np.abs(A.db(got) - A.db(want))) <= LIMITS["magnitude_db"], level
        assert np.max(np.abs(np.degrees(np.angle(got / want)))) <= LIMITS["phase_deg"], level


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("ref", ["B06", "B07", "B08"])
def test_harmonics_match_analytic(ref, preset):
    m, _ = measured(ref, preset)
    checked = 0
    for (f, _level), res in m.tones.items():
        want = truth.harmonics(ref, res["input_amplitude"], f)
        got = res["harmonics"]
        for i in range(1, 9):
            if np.isnan(got[i]) or f * (i + 1) > 20000:
                continue
            if A.db(abs(want[i])) - A.db(abs(want[0])) < LIMITS["harmonic_floor_dbc"]:
                continue
            assert abs(A.db(abs(got[i])) - A.db(abs(want[i]))) <= LIMITS["harmonic_db"], (f, _level, i + 1)
            checked += 1
    assert checked > 10


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("ref", [r for r in ALL if truth.info(r)["deterministic"]])
def test_repeatability_floor(ref, preset):
    m, _ = measured(ref, preset)
    assert m.floor_db <= LIMITS["repeat_null_db"]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("ref", ALL)
def test_behaviour_class(ref, preset):
    _, p = measured(ref, preset)
    t = truth.info(ref)
    for key in ("linear", "memory", "deterministic", "time_invariant"):
        if key in t:
            assert p[key] == t[key], key
    assert not p["block_size_dependent"]
    assert math.isfinite(p["memory_seconds"])
