"""The recurrent family's place and time in the fit schedule (M5 step 1)."""
import time

import numpy as np
import pytest

from lab.fit import recurrent as rec
from lab.fit import refine


LONG = {"linear": False, "memory": "long", "memory_seconds": 1.0, "lookahead_samples": 0}


def test_recurrent_runs_after_one_curve_round_for_long_memory(monkeypatch):
    monkeypatch.setattr(rec, "available", lambda: True)
    families = [f for f, _ in refine.schedule(LONG, 48000)]
    assert families[:2] == ["dynamic_curve", "recurrent"] and families.count("recurrent") == 1
    assert "dynamic_curve" in families[2:]
    assert [f for f, _ in refine.schedule(LONG, 48000, quick=True)][1:3] == ["recurrent", "recurrent"]
    # Full runs are bounded by time, not by a small step count.
    assert all(c.steps >= 20000 for f, c in refine.schedule(LONG, 48000) if f == "recurrent")


def test_no_recurrent_without_framework(monkeypatch):
    monkeypatch.setattr(rec, "available", lambda: False)
    assert "recurrent" not in [f for f, _ in refine.schedule(LONG, 48000)]
    assert refine.schedule(LONG, 48000)[0][0] == "dynamic_curve"


def test_static_targets_keep_their_schedule(monkeypatch):
    monkeypatch.setattr(rec, "available", lambda: True)
    prof = {"linear": False, "memory": "short", "memory_seconds": 0.01}
    assert {f for f, _ in refine.schedule(prof, 48000)} == {"wiener_hammerstein"}


def test_pick_device(monkeypatch):
    pytest.importorskip("torch")
    assert rec.pick_device("cpu") == "cpu"
    monkeypatch.setenv(rec.DEVICE_ENV, "cpu")
    assert rec.pick_device() == "cpu"
    monkeypatch.setenv(rec.DEVICE_ENV, "auto")
    assert rec.pick_device() in ("cpu", "cuda")      # never mps unless asked
    assert rec.pick_device("mps") == "mps"
    with pytest.raises(ValueError):
        rec.pick_device("tpu")


def test_training_stops_at_time_limit_and_returns_cpu_model():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000) * 0.3
    y = np.tanh(2 * x) / 2
    cfg = rec.RNNConfig(hidden=4, seq=512, warm=64, batch=2, steps=10 ** 6, time_limit_s=2.0, device="cpu")
    t = time.monotonic()
    msgs = []
    m = rec.fit_recurrent([(x, y, None)], 48000, cfg, progress=msgs.append)
    assert time.monotonic() - t < 30
    assert any("time limit" in s for s in msgs)
    assert any("on cpu" in s for s in msgs)
    assert m.w_hh.shape == (12, 4) and np.isfinite(m.process(x[:1000])).all()


def _identity_rnn(hidden):
    from lab.models import RecurrentModel
    z = np.zeros
    return RecurrentModel(48000, z((3 * hidden, 2)), z((3 * hidden, hidden)), z(3 * hidden), z(3 * hidden),
                          z((2, hidden)), z(2), np.ones(1))


def test_recurrent_rounds_share_half_the_budget(isolated_data_root, monkeypatch):
    """Two recurrent rounds (quick) split RECURRENT_SHARE of the budget; the
    curve families still get the rest."""
    from dataclasses import replace

    from lab.capture import run_capture
    from lab.dataset import DatasetConfig
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=6.0, dev_s=3.0, test_s=3.0, diag_s=3.0)
    cap = run_capture(open_backend("benchmark", "B12"), MeasureConfig.preset("quick"), cfg)
    assert cap.record["profile"]["memory"] == "long"
    limits, order = [], []

    def fake_rec(train, fs, c, init=None, progress=None):
        limits.append(c.time_limit_s)
        order.append("recurrent")
        return _identity_rnn(c.hidden)

    def fake_dyn(train, fs, c, progress=None, start=None):
        order.append("dynamic_curve")
        return _identity_rnn(4)

    monkeypatch.setattr(rec, "available", lambda: True)
    monkeypatch.setattr(rec, "fit_recurrent", fake_rec)
    monkeypatch.setattr(refine, "fit_dynamic", fake_dyn)
    monkeypatch.setattr(refine, "fixed_filter", lambda m: None)
    refine.refine(cap, budget_s=1000.0, quick=True, resume=False)
    assert order[:3] == ["dynamic_curve", "recurrent", "recurrent"]
    share = 1000.0 * refine.RECURRENT_SHARE
    assert limits[0] == pytest.approx(share / 2, rel=0.05)      # two rounds
    # The first round finished at once, so the second may use the rest of the share.
    assert share - 10 < limits[1] <= share


def test_lookahead_targets_keep_the_recurrent_round(monkeypatch):
    monkeypatch.setattr(rec, "available", lambda: True)
    families = [f for f, _ in refine.schedule({**LONG, "lookahead_samples": 12}, 48000)]
    assert families[:4] == ["lookahead_gain", "dynamic_curve", "recurrent", "lookahead_gain"]


def test_borderline_memory_schedules_both_kinds(monkeypatch):
    monkeypatch.setattr(rec, "available", lambda: False)
    long_b = [f for f, _ in refine.schedule({**LONG, "memory_borderline": True}, 48000)]
    assert long_b[:2] == ["wiener_hammerstein"] * 2 and "dynamic_curve" in long_b[2:]
    short_b = {**LONG, "memory": "short", "memory_seconds": 0.01, "memory_borderline": True}
    fams = [f for f, _ in refine.schedule(short_b, 48000)]
    assert fams[0] == "wiener_hammerstein" and fams[-1] == "dynamic_curve"
    assert fams.index("dynamic_curve") > max(i for i, f in enumerate(fams) if f == "wiener_hammerstein")


def test_training_survives_non_finite_steps():
    """A loss that overflows does not leave NaN weights: training returns to
    the last finite weights and stops if it keeps diverging."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000) * 0.3
    y = np.full_like(x, np.inf)
    msgs = []
    cfg = rec.RNNConfig(hidden=4, seq=256, warm=64, batch=2, steps=1000, device="cpu")
    m = rec.fit_recurrent([(x, y, None)], 48000, cfg, progress=msgs.append)
    assert any("keeps diverging" in s for s in msgs)
    assert all(np.isfinite(t).all() for t in (m.w_ih, m.w_hh, m.b_ih, m.b_hh, m.w_out, m.b_out, m.skip))


def test_a_non_finite_round_is_discarded(isolated_data_root, monkeypatch):
    from dataclasses import replace

    from lab.capture import run_capture
    from lab.dataset import DatasetConfig
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=6.0, dev_s=3.0, test_s=3.0, diag_s=3.0)
    cap = run_capture(open_backend("benchmark", "B12"), MeasureConfig.preset("quick"), cfg)

    def nan_rec(train, fs, c, init=None, progress=None):
        m = _identity_rnn(c.hidden)
        m.skip = np.array([np.nan])
        return m

    seen = []
    monkeypatch.setattr(rec, "available", lambda: True)
    monkeypatch.setattr(rec, "fit_recurrent", nan_rec)
    monkeypatch.setattr(refine, "fit_dynamic", lambda train, fs, c, progress=None, start=None: _identity_rnn(4))
    monkeypatch.setattr(refine, "fixed_filter", lambda m: None)
    fit = refine.refine(cap, budget_s=1000.0, quick=True, resume=False, progress=seen.append)
    assert any("not finite" in s for s in seen)
    assert np.isfinite(fit.history).all() and fit.model.skip[0] == 1.0


def test_a_family_too_slow_for_the_rest_is_skipped_not_the_fit(isolated_data_root, monkeypatch):
    """A second static round that would overrun is skipped; the recurrent and
    curve rounds after it still run in the time left."""
    from dataclasses import replace
    from types import SimpleNamespace

    from lab.capture import run_capture
    from lab.dataset import DatasetConfig
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=6.0, dev_s=3.0, test_s=3.0, diag_s=3.0)
    cap = run_capture(open_backend("benchmark", "B12"), MeasureConfig.preset("quick"), cfg)
    cap.record["profile"] = {**cap.record["profile"], "memory": "long", "memory_borderline": True}
    now = [0.0]
    order = []

    def fake(family, cost, hidden=4):
        def fit(*a, **k):
            order.append(family)
            now[0] += cost
            m = _identity_rnn(hidden)
            m.skip = np.array([0.5])       # never good enough to stop early
            return m
        return fit

    monkeypatch.setattr(refine, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(rec, "available", lambda: True)
    monkeypatch.setattr(refine, "fit_wh", fake("wiener_hammerstein", 600.0))
    monkeypatch.setattr(rec, "fit_recurrent", lambda train, fs, c, init=None, progress=None:
                        fake("recurrent", 100.0, c.hidden)())
    monkeypatch.setattr(refine, "fit_dynamic", fake("dynamic_curve", 50.0))
    monkeypatch.setattr(refine, "fixed_filter", lambda m: None)
    monkeypatch.setattr(refine.aliasing, "supports_variants", lambda m: False)
    seen = []
    fit = refine.refine(cap, budget_s=1000.0, quick=True, resume=False, progress=seen.append)
    assert order[0] == "wiener_hammerstein" and order.count("wiener_hammerstein") == 1
    assert "recurrent" in order and "dynamic_curve" in order
    assert any("skipped" in s for s in seen)
    assert fit.seconds <= 1000.0


def test_rounds_before_the_recurrent_one_leave_it_its_share(isolated_data_root, monkeypatch):
    """A slow first curve round is capped at what the recurrent share leaves,
    so the recurrent round still gets most of the budget."""
    from dataclasses import replace
    from types import SimpleNamespace

    from lab.capture import run_capture
    from lab.dataset import DatasetConfig
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=6.0, dev_s=3.0, test_s=3.0, diag_s=3.0)
    cap = run_capture(open_backend("benchmark", "B12"), MeasureConfig.preset("quick"), cfg)
    now = [0.0]
    limits = {}

    def fake(family, hidden=4):
        def fit(train, fs, c, *a, **k):
            limits.setdefault(family, []).append(c.time_limit_s)
            now[0] += c.time_limit_s       # every fit uses all it is given
            m = _identity_rnn(hidden)
            m.skip = np.array([0.5])
            return m
        return fit

    monkeypatch.setattr(refine, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(rec, "available", lambda: True)
    monkeypatch.setattr(rec, "fit_recurrent", lambda train, fs, c, init=None, progress=None:
                        fake("recurrent", c.hidden)(train, fs, c))
    monkeypatch.setattr(refine, "fit_dynamic", fake("dynamic_curve"))
    monkeypatch.setattr(refine, "fixed_filter", lambda m: None)
    monkeypatch.setattr(refine.aliasing, "supports_variants", lambda m: False)
    monkeypatch.setattr(refine, "schedule", lambda *a, **k: [
        ("dynamic_curve", refine.DynConfig()), ("recurrent", rec.RNNConfig(hidden=24)),
        ("dynamic_curve", refine.DynConfig(seed=1))])
    refine.refine(cap, budget_s=3000.0, quick=True, resume=False)
    assert limits["dynamic_curve"][0] == pytest.approx(3000.0 * (1 - refine.RECURRENT_SHARE))
    assert limits["recurrent"][0] >= 0.75 * 3000.0


def test_static_rounds_do_not_use_up_the_curve_rounds_share(isolated_data_root, monkeypatch):
    """Two slow static rounds first (a borderline target) still leave the
    first curve round its share: a stateful saturator's exact fit comes
    from a curve round."""
    from dataclasses import replace
    from types import SimpleNamespace

    from lab.capture import run_capture
    from lab.dataset import DatasetConfig
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=6.0, dev_s=3.0, test_s=3.0, diag_s=3.0)
    cap = run_capture(open_backend("benchmark", "B12"), MeasureConfig.preset("quick"), cfg)
    now = [0.0]
    limits = {}

    def fake(family, hidden=4, cost=None):
        def fit(train, fs, c, *a, **k):
            limits.setdefault(family, []).append(c.time_limit_s)
            now[0] += c.time_limit_s if cost is None else min(cost, c.time_limit_s)
            m = _identity_rnn(hidden)
            m.skip = np.array([0.5])
            return m
        return fit

    monkeypatch.setattr(refine, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(rec, "available", lambda: True)
    monkeypatch.setattr(rec, "fit_recurrent", lambda train, fs, c, init=None, progress=None:
                        fake("recurrent", c.hidden)(train, fs, c))
    monkeypatch.setattr(refine, "fit_wh", fake("wiener_hammerstein", cost=800.0))
    monkeypatch.setattr(refine, "fit_dynamic", fake("dynamic_curve", cost=500.0))
    monkeypatch.setattr(refine, "fixed_filter", lambda m: None)
    monkeypatch.setattr(refine.aliasing, "supports_variants", lambda m: False)
    monkeypatch.setattr(refine, "schedule", lambda *a, **k: [
        ("wiener_hammerstein", refine.WHConfig()), ("wiener_hammerstein", refine.WHConfig(branches=2)),
        ("dynamic_curve", refine.DynConfig()), ("recurrent", rec.RNNConfig(hidden=24)),
        ("dynamic_curve", refine.DynConfig(seed=1)), ("dynamic_curve", refine.DynConfig(seed=2))])
    refine.refine(cap, budget_s=7200.0, quick=True, resume=False)
    assert limits["dynamic_curve"][0] == pytest.approx(7200.0 * (1 - refine.RECURRENT_SHARE))


def test_an_untimed_round_needs_room(isolated_data_root, monkeypatch):
    """A curve round with no earlier round of its family to time it does not
    start in the last minutes: its closing solves run past its own limit."""
    from dataclasses import replace
    from types import SimpleNamespace

    from lab.capture import run_capture
    from lab.dataset import DatasetConfig
    from lab.measure import MeasureConfig
    from lab.render import open_backend
    cfg = replace(DatasetConfig.preset("quick"), train_s=6.0, dev_s=3.0, test_s=3.0, diag_s=3.0)
    cap = run_capture(open_backend("benchmark", "B12"), MeasureConfig.preset("quick"), cfg)
    now = [0.0]
    ran = []

    def fit_rec(train, fs, c, init=None, progress=None):
        ran.append("recurrent")
        now[0] += 2850.0                      # leaves less than UNTIMED_MIN_S
        m = _identity_rnn(c.hidden)
        m.skip = np.array([0.5])
        return m

    def fit_dyn(*a, **k):
        ran.append("dynamic_curve")
        raise AssertionError("an untimed curve round started with too little time left")

    monkeypatch.setattr(refine, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(rec, "available", lambda: True)
    monkeypatch.setattr(rec, "fit_recurrent", fit_rec)
    monkeypatch.setattr(refine, "fit_dynamic", fit_dyn)
    monkeypatch.setattr(refine, "fixed_filter", lambda m: None)
    monkeypatch.setattr(refine.aliasing, "supports_variants", lambda m: False)
    monkeypatch.setattr(refine, "schedule", lambda *a, **k: [
        ("recurrent", rec.RNNConfig(hidden=4)), ("dynamic_curve", refine.DynConfig())])
    seen = []
    refine.refine(cap, budget_s=3000.0, quick=True, resume=False, progress=seen.append)
    assert ran == ["recurrent"]
    assert any("no earlier round to time it" in s for s in seen)


def test_learning_rate_recovers_after_non_finite_steps(monkeypatch):
    """Two overflows in a row halve the peak rate; good steps double it
    back, so early overflows do not leave training crawling."""
    torch = pytest.importorskip("torch")
    import lab.fit.recurrent as r
    monkeypatch.setattr(r, "LR_RECOVER_STEPS", 5)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000).astype(np.float64) * 0.3
    said = []
    calls = [0]
    orig = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm):
        calls[0] += 1
        n = orig(params, max_norm)
        return torch.tensor(float("nan")) if calls[0] in (2, 3) else n
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    cfg = r.RNNConfig(hidden=4, seq=256, warm=64, batch=2, steps=40, time_limit_s=60.0, device="cpu")
    r.fit_recurrent([(x, 0.5 * x, 0)], 8000, cfg, progress=said.append)
    assert sum("non-finite gradient" in s for s in said) == 2
    assert any("peak learning rate back to" in s for s in said)


def test_targets_that_make_dc_keep_it():
    """An asymmetric target's DC is real: the recurrent round then fits
    without the DC blocker."""
    from types import SimpleNamespace
    tone = lambda dc: {"harmonics": np.array([1.0, 0.1]), "dc": dc}
    assert refine.makes_dc(SimpleNamespace(tones={(100, -6): tone(0.0), (1000, -6): tone(0.02)}))
    assert not refine.makes_dc(SimpleNamespace(tones={(100, -6): tone(1e-6)}))


def test_one_bad_batch_keeps_the_learning_rate(monkeypatch):
    """A single overflow skips its batch without halving the rate."""
    torch = pytest.importorskip("torch")
    import lab.fit.recurrent as r
    x = np.random.default_rng(1).standard_normal(20000) * 0.3
    calls = [0]
    orig = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm):
        calls[0] += 1
        n = orig(params, max_norm)
        return torch.tensor(float("nan")) if calls[0] in (3, 10) else n
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    said = []
    cfg = r.RNNConfig(hidden=4, seq=256, warm=64, batch=2, steps=20, time_limit_s=60.0, device="cpu")
    r.fit_recurrent([(x, 0.5 * x, 0)], 8000, cfg, progress=said.append)
    bad = [s for s in said if "non-finite gradient" in s]
    assert len(bad) == 2 and all(f"peak learning rate {cfg.lr:.1e}" in s for s in bad)


def test_silent_windows_do_not_blow_up_the_loss():
    """A target with long silences trains without overflow."""
    pytest.importorskip("torch")
    import lab.fit.recurrent as r
    rng = np.random.default_rng(2)
    x = rng.standard_normal(40000) * 0.3
    x[5000:30000] = 0.0
    said = []
    cfg = r.RNNConfig(hidden=4, seq=256, warm=64, batch=4, steps=60, time_limit_s=60.0, device="cpu")
    m = r.fit_recurrent([(x, np.tanh(2 * x), 0)], 8000, cfg, progress=said.append)
    assert not any("non-finite" in s for s in said)
    assert np.all(np.isfinite(m.process(x[:4000])))
