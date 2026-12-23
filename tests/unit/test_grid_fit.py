"""Knob-conditioned recurrent models on a settings grid: playback at any
knob value, training on several settings at once, and the held-out settings
kept out of fitting and in the exam. No plugin is loaded."""
import numpy as np
import pytest

from lab import catalogue, grid, records
from lab.models import RecurrentModel

FX = [{"name": "Shiny Crunch", "vendor": "Acmeish Audio", "version": "2.1"}]
KNOB = {"pid": "P001", "name": "drive", "low": 0.0, "high": 100.0, "value": 0.0}


def _cond(hidden=4, seed=0, dc_block_hz=5.0):
    rng = np.random.default_rng(seed)
    return RecurrentModel(48000, rng.normal(0, .5, (3 * hidden, 4)), rng.normal(0, .5, (3 * hidden, hidden)),
                          rng.normal(0, .1, 3 * hidden), rng.normal(0, .1, 3 * hidden),
                          rng.normal(0, .5, (2, hidden)), rng.normal(0, .1, 2), np.ones(1),
                          dc_block_hz=dc_block_hz, knob=dict(KNOB))


def test_conditioned_model_is_silent_in_silence_at_every_setting():
    m = _cond(dc_block_hz=0.0)
    for v in (0, 40, 100):
        m.set_knob(v)
        m.h = m.h_rest.copy()
        assert np.max(np.abs(m.process_block(np.zeros(2000)))) < 1e-10
    # the rest state moves with the knob
    assert not np.allclose(m.set_knob(0).h_rest, m.set_knob(100).h_rest)


def test_conditioned_model_plays_each_setting_and_survives_a_reload():
    m = _cond()
    x = 0.5 * np.sin(2 * np.pi * 220 * np.arange(4800) / 48000)
    a, b = m.set_knob(20).process(x), m.set_knob(80).process(x)
    assert np.max(np.abs(a - b)) > 1e-3
    again = RecurrentModel.from_parts(48000, m.config(), m.tensors())
    assert again.knob["value"] == 80
    assert np.array_equal(again.set_knob(20).process(x), a)
    with pytest.raises(ValueError, match="knob"):
        RecurrentModel(48000, m.w_ih, m.w_hh, m.b_ih, m.b_hh, m.w_out, m.b_out, m.skip)


def test_conditioned_numpy_matches_training_framework():
    torch = pytest.importorskip("torch")
    m = _cond(dc_block_hz=0.0).set_knob(30)
    c = m.knob_c
    gru = torch.nn.GRU(4, 4, batch_first=True).double()
    with torch.no_grad():
        gru.weight_ih_l0.copy_(torch.tensor(m.w_ih))
        gru.weight_hh_l0.copy_(torch.tensor(m.w_hh))
        gru.bias_ih_l0.copy_(torch.tensor(m.b_ih))
        gru.bias_hh_l0.copy_(torch.tensor(m.b_hh))
    x = np.random.default_rng(1).normal(0, .3, 500)
    tx = torch.tensor(x).view(1, -1, 1)
    feats = torch.cat([tx, tx * tx, torch.full_like(tx, c), c * tx], dim=-1)
    with torch.no_grad():
        h = gru(feats)[0][0].numpy()
    ro = h @ m.w_out.T + m.b_out
    want = m.skip[0] * x + (h - m.h_rest) @ m.w_out[0] + x * ro[:, 1]
    assert np.max(np.abs(m.process(x) - want)) < 1e-9


def _pairs(values, seconds=0.3, fs=48000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for v in values:
        x = rng.normal(0, .3, int(seconds * fs))
        g = 1 + 4 * v / 100
        out.append((x, np.tanh(g * x) / g, 0, v))
    return out


def test_one_model_learns_several_settings():
    pytest.importorskip("torch")
    from lab.fit import recurrent as rec
    from lab.fit.data import dev_esr
    cfg = rec.RNNConfig(hidden=8, steps=150, lr=1e-2, seq=1024, warm=128, batch=8, seed=0, device="cpu")
    train = [(x, y, w, v / 100) for x, y, w, v in _pairs([0, 50, 100])]
    m = rec.fit_recurrent(train, 48000, cfg, knob=dict(KNOB))
    assert m.w_ih.shape == (24, 4) and m.knob["name"] == "drive"
    for x, y, w, v in _pairs([0, 100], seed=5):
        assert dev_esr(m.set_knob(v), [(x, y, 1000)]) < 0.1
    with pytest.raises(ValueError, match="knob value"):
        rec.fit_recurrent([p[:3] for p in train], 48000, cfg, knob=dict(KNOB))


@pytest.fixture
def pts(tmp_path, isolated_data_root):
    bundle = tmp_path / "plugs" / "Shiny Crunch.vst3"
    bundle.mkdir(parents=True)
    pid = catalogue.add(bundle, "saturation", 0, effects=FX)
    catalogue.set_setting(f"{pid}-b", ["Style=Warm", "Drive=50"], [], "warm")
    catalogue.set_grid(pid, "drive", [0, 20, 40, 60, 80, 100], [40, 80], text="Drive={v}", base="b")
    return grid.points(pid, "drive", captures={p["label"]: f"cap_{p['value']}"
                                               for p in catalogue.grid_points(pid, "drive")})


def _fake_grid(monkeypatch, pts, opened):
    """Stand-in capture records whose reads are logged in `opened`."""
    recs, audio = {}, {}
    rng = np.random.default_rng(0)
    for p in pts:
        splits = {}
        for split in ("train", "dev", "diag", "test"):
            items = []
            for k in range(2):
                x = f"in_{split}{k}"
                y = f"out_{p.value}_{split}{k}"
                if x not in audio:
                    audio[x] = rng.normal(0, .3, 6000)
                audio[y] = np.tanh((1 + p.value / 25) * audio[x])
                items.append({"signal_id": f"{split}{k}", "input": f"audio/{x}.wav", "output": f"audio/{y}.wav",
                              "warmup": 0})
            splits[split] = items
        recs[p.capture_id] = {"id": p.capture_id, "splits": splits, "render": {"sample_rate_hz": 48000}}

    def read(kind, rid):
        opened.append(rid)
        return recs[rid]

    def get_audio(sha):
        opened.append(sha)
        return audio[sha], 48000

    monkeypatch.setattr(records, "read_record", read)
    monkeypatch.setattr(records, "get_audio", get_audio)


def test_a_grid_fit_never_opens_a_held_out_setting(pts, monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from lab.fit import grid as gfit
    opened, saved = [], {}
    _fake_grid(monkeypatch, pts, opened)
    monkeypatch.setattr(gfit, "load_capture", lambda cid: SimpleNamespace(
        record=records.read_record("captures", cid), measurement=None))
    monkeypatch.setattr(gfit, "makes_dc", lambda m: False)

    def save(model, capture, config_extra):
        saved.update(model=model, capture=capture, extra=config_extra)
        return {"id": "mdl_x"}
    monkeypatch.setattr("lab.package.save_package", save)
    res = gfit.fit_grid(pts[0].label.split("-")[0], "drive", budget_s=60, quick=True, pts=pts)
    held = [p for p in pts if p.role == "held_out"]
    assert held and not any(p.capture_id in opened for p in held)
    assert not any(f"out_{p.value}_" in o for p in held for o in opened)
    assert not any("_test" in o or "_diag" in o for o in opened)
    assert set(res.dev_by_setting) == {p.label for p in pts if p.role == "fit"}
    assert saved["extra"]["grid"]["held_out"] == [p.label for p in held]
    assert saved["model"].knob["low"] == 0 and saved["model"].knob["high"] == 100


def test_the_grid_exam_examines_every_setting_held_out_ones_included(pts, monkeypatch):
    from types import SimpleNamespace
    from lab.validate import run
    pid = pts[0].label.split("-")[0]
    fitted = [{"label": p.label, "value": p.value, "capture_id": p.capture_id} for p in pts if p.role == "fit"]
    man = {"id": "mdl_x", "config": {"grid": {"pid": pid, "knob": "drive", "fit": fitted,
                                              "held_out": [p.label for p in pts if p.role == "held_out"]}}}
    model = _cond()
    monkeypatch.setattr(run, "load_package", lambda mid, sample_rate=None: (man, model))
    monkeypatch.setattr(grid, "points", lambda p, k: pts)
    monkeypatch.setattr(grid, "check_shared", lambda p: [])
    monkeypatch.setattr("lab.capture.load_capture", lambda cid: SimpleNamespace(record={"id": cid}))
    # the fit settings' captures were given a newer test split since the fit
    monkeypatch.setattr(records, "read_record", lambda kind, rid: {"id": rid + "_gen1", "parent_capture": rid})
    seen = []
    monkeypatch.setattr(run, "validate", lambda cap, m, mod, **kw: seen.append(
        (cap.record["id"], kw["knob"], kw["grid_role"])) or {})
    run.exam_grid(pid, "drive", "mdl_x")
    assert seen == [(p.capture_id, p.value, p.role) for p in pts]
    # a package that claims to have fitted a held-out setting is refused
    man["config"]["grid"]["fit"].append({"label": f"{pid}-drive40", "value": 40, "capture_id": "cap_40"})
    with pytest.raises(ValueError, match="held out"):
        run.exam_grid(pid, "drive", "mdl_x")


def test_gain_form_plays_and_reloads():
    m0 = _cond()
    knob = {**KNOB, "form": "gain"}
    gain = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    m = RecurrentModel(48000, m0.w_ih, m0.w_hh, m0.b_ih, m0.b_hh, m0.w_out, m0.b_out, m0.skip,
                       dc_block_hz=5.0, knob=knob, knob_gain=gain)
    assert m.set_knob(100).knob_gains() == pytest.approx((np.e, 1 / np.e))
    x = 0.3 * np.sin(2 * np.pi * 220 * np.arange(4800) / 48000)
    again = RecurrentModel.from_parts(48000, m.config(), m.tensors())
    assert np.array_equal(again.set_knob(30).process(x), m.set_knob(30).process(x))
    with pytest.raises(ValueError, match="gain law"):
        RecurrentModel(48000, m0.w_ih, m0.w_hh, m0.b_ih, m0.b_hh, m0.w_out, m0.b_out, m0.skip, knob=knob)


def test_gain_form_trains():
    pytest.importorskip("torch")
    from lab.fit import recurrent as rec
    cfg = rec.RNNConfig(hidden=4, steps=30, lr=1e-2, seq=512, warm=64, batch=4, seed=0, device="cpu")
    train = [(x, y, w, v / 100) for x, y, w, v in _pairs([0, 100], seconds=0.1)]
    m = rec.fit_recurrent(train, 48000, cfg, knob={**KNOB, "form": "gain"})
    assert m.knob_gain.shape == (2, 3) and np.any(m.knob_gain != 0)


def test_a_left_out_setting_is_scored_but_not_trained(pts, monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from lab.fit import grid as gfit
    opened, saved = [], {}
    _fake_grid(monkeypatch, pts, opened)
    monkeypatch.setattr(gfit, "load_capture", lambda cid: SimpleNamespace(
        record=records.read_record("captures", cid), measurement=None))
    monkeypatch.setattr(gfit, "makes_dc", lambda m: False)
    monkeypatch.setattr("lab.package.save_package", lambda model, capture, config_extra:
                        saved.update(extra=config_extra) or {"id": "mdl_x"})
    pid = pts[0].label.split("-")[0]
    res = gfit.fit_grid(pid, "drive", budget_s=60, quick=True, pts=pts, leave_out=[f"{pid}-drive60"])
    assert not any("out_60_train" in o for o in opened)
    assert f"{pid}-drive60" in res.dev_by_setting
    assert [f["label"] for f in saved["extra"]["grid"]["fit"]] == [f"{pid}-drive0", f"{pid}-drive20", f"{pid}-drive100"]
    with pytest.raises(grid.GridError, match="only fit settings"):
        gfit.fit_grid(pid, "drive", budget_s=60, quick=True, pts=pts, leave_out=[f"{pid}-drive40"])


def test_a_newer_test_generation_must_be_newer():
    from lab.capture import Capture, new_test_split
    cap = Capture({"id": "cap_x", "test_generation": 1}, None)
    with pytest.raises(ValueError, match="not newer"):
        new_test_split(cap, None, generation=1)


def test_heavy_settings_can_be_drawn_more_often(pts, monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from lab.fit import grid as gfit
    opened, said = [], []
    _fake_grid(monkeypatch, pts, opened)
    monkeypatch.setattr(gfit, "load_capture", lambda cid: SimpleNamespace(
        record=records.read_record("captures", cid), measurement=None))
    monkeypatch.setattr(gfit, "makes_dc", lambda m: False)
    monkeypatch.setattr("lab.package.save_package", lambda model, capture, config_extra: {"id": "mdl_x"})
    pid = pts[0].label.split("-")[0]
    gfit.fit_grid(pid, "drive", budget_s=30, quick=True, pts=pts, repeat_from=60, repeat=3, progress=said.append)
    # 4 fit settings x 2 training segments, the two from 60 up drawn 3 times
    assert any("16 training segments" in m for m in said)


def test_render_plays_a_grid_model_at_a_knob_value(tmp_path, monkeypatch):
    import soundfile as sf
    from lab import cli
    m = _cond()
    man = {"id": "mdl_k", "latency_samples": 0, "extra_delay_samples": 0, "provenance": "synthetic",
           "runtime_limits": {"max_input_peak": 2.0}, "config": m.config()}
    monkeypatch.setattr("lab.package.load_package", lambda mid, sample_rate=None: (
        man, RecurrentModel.from_parts(48000, m.config(), m.tensors())))
    x = (0.3 * np.sin(2 * np.pi * 110 * np.arange(9600) / 48000)).astype(np.float32)
    sf.write(tmp_path / "in.wav", x, 48000, subtype="FLOAT")
    assert cli.main(["-q", "render", "model:mdl_k", str(tmp_path / "in.wav"), str(tmp_path / "o.wav"),
                     "--knob", "80"]) == 0
    y, _ = sf.read(tmp_path / "o.wav", dtype="float64")
    want = _cond().set_knob(80).process(x.astype(np.float64))
    assert np.max(np.abs(y - want)) < 1e-5


def test_longer_training_windows_shrink_the_batch(pts, monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from lab.fit import grid as gfit
    opened, cfgs = [], []
    _fake_grid(monkeypatch, pts, opened)
    monkeypatch.setattr(gfit, "load_capture", lambda cid: SimpleNamespace(
        record=records.read_record("captures", cid), measurement=None))
    monkeypatch.setattr(gfit, "makes_dc", lambda m: False)
    monkeypatch.setattr("lab.package.save_package", lambda model, capture, config_extra: {"id": "mdl_x"})
    real = gfit.rec.fit_recurrent
    monkeypatch.setattr(gfit.rec, "fit_recurrent", lambda tr, fs, cfg, **kw: cfgs.append(cfg) or real(tr, fs, cfg, **kw))
    pid = pts[0].label.split("-")[0]
    gfit.fit_grid(pid, "drive", budget_s=30, quick=True, pts=pts, window_s=0.08)
    assert cfgs[0].seq == 3840 and cfgs[0].warm == 960 and cfgs[0].batch == 2


def test_pre_emphasis_loss_trains():
    pytest.importorskip("torch")
    from lab.fit import recurrent as rec
    cfg = rec.RNNConfig(hidden=4, steps=20, lr=1e-2, seq=512, warm=64, batch=4, seed=0, device="cpu",
                        pre_emphasis=0.85)
    train = [(x, y, w, v / 100) for x, y, w, v in _pairs([0, 100], seconds=0.1)]
    m = rec.fit_recurrent(train, 48000, cfg, knob=dict(KNOB))
    assert all(np.all(np.isfinite(t)) for t in m.tensors().values())
