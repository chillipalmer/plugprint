"""Settings grids: catalogue storage, grid labels, and the sealed held-out
settings. No plugin is loaded; captures are stand-ins."""
import numpy as np
import pytest

from lab import catalogue, grid, records
from lab.dataset import SplitLocked

FX = [{"name": "Shiny Crunch", "vendor": "Acmeish Audio", "version": "2.1"}]


@pytest.fixture
def pid(tmp_path, isolated_data_root):
    bundle = tmp_path / "plugs" / "Shiny Crunch.vst3"
    bundle.mkdir(parents=True)
    p = catalogue.add(bundle, "saturation", 0, effects=FX)
    catalogue.set_setting(f"{p}-b", ["Style=Warm", "Drive=50", "Output=1.3"], [], "warm, drive 50")
    return p


def test_grid_labels_resolve_on_their_base_setting(pid):
    catalogue.set_grid(pid, "drive", [0, 20, 40, 60, 80, 100], [40, 80], text="Drive={v}", base="b")
    pts = catalogue.grid_points(pid, "drive")
    assert [(p["label"], p["role"]) for p in pts][:3] == [
        (f"{pid}-drive0", "fit"), (f"{pid}-drive20", "fit"), (f"{pid}-drive40", "held_out")]
    r = catalogue.resolve(f"{pid}-drive60")
    assert r["texts"] == ["Style=Warm", "Output=1.3", "Drive=60"]
    assert r["grid"] == {"knob": "drive", "value": 60, "held_out": False}
    assert catalogue.resolve(f"{pid}-drive80")["grid"]["held_out"]
    assert catalogue.is_label(f"{pid}-drive60") and not catalogue.is_label(f"{pid}-Drive60")
    with pytest.raises(catalogue.CatalogueError, match="not on"):
        catalogue.resolve(f"{pid}-drive50")


def test_grid_by_normalised_value_replaces_a_text_setting(pid):
    catalogue.set_grid(pid, "drive", [0, 25, 50, 100], [25], value="Drive", base="b")
    r = catalogue.resolve(f"{pid}-drive25")
    assert r["texts"] == ["Style=Warm", "Output=1.3"]
    assert r["values"] == ["Drive=0.25"]


@pytest.mark.parametrize("kw, msg", [
    (dict(values=[0, 50], held_out=[50]), "at least three"),
    (dict(values=[0, 50, 100], held_out=[0]), "between fitted ones"),
    (dict(values=[0, 50, 100], held_out=[30]), "on the grid"),
    (dict(values=[0, 50, 100], held_out=[]), "hold out at least one"),
])
def test_bad_grids_are_refused(pid, kw, msg):
    with pytest.raises(catalogue.CatalogueError, match=msg):
        catalogue.set_grid(pid, "drive", kw["values"], kw["held_out"], text="Drive={v}")


def test_knob_text_needs_a_place_for_the_value(pid):
    with pytest.raises(catalogue.CatalogueError, match=r"\{v\}"):
        catalogue.set_grid(pid, "drive", [0, 50, 100], [50], text="Drive=50")


def _fake_captures(monkeypatch, pts, odd_one=None):
    """Stand-in capture records: every setting has train, dev and test items
    on the same inputs; the output tells which setting and split it is."""
    recs, audio = {}, {}
    for p in pts:
        splits = {}
        for split in ("train", "dev", "diag", "test"):
            items = []
            for k in range(2):
                sig = f"{split}{k}" if p.label != odd_one else f"other{split}{k}"
                x = f"in_{sig}"
                y = f"out_{p.label}_{split}{k}"
                audio[x] = np.full(8, 0.1)
                audio[y] = np.full(8, float(p.value))
                items.append({"signal_id": sig, "input": f"audio/{x}.wav", "output": f"audio/{y}.wav"})
            splits[split] = items
        recs[p.capture_id] = {"id": p.capture_id, "splits": splits}
    monkeypatch.setattr(records, "read_record", lambda kind, rid: recs[rid])
    monkeypatch.setattr(records, "get_audio", lambda sha: (audio[sha], 48000))


def _points(pid):
    catalogue.set_grid(pid, "drive", [0, 20, 40, 60, 80, 100], [40, 80], text="Drive={v}", base="b")
    return grid.points(pid, "drive", captures={p["label"]: f"cap_{p['value']}"
                                               for p in catalogue.grid_points(pid, "drive")})


def test_fitting_never_opens_a_held_out_setting(pid, monkeypatch):
    pts = _points(pid)
    _fake_captures(monkeypatch, pts)
    view = grid.GridView(pts, "fit")
    knobs = {k for split in ("train", "dev") for *_, k in view.pairs(split)}
    assert knobs == {0, 20, 60, 100}
    outs = {float(y[0]) for split in ("train", "dev") for _, y, _, _ in view.pairs(split)}
    assert outs.isdisjoint({40.0, 80.0})
    with pytest.raises(SplitLocked, match="held-out"):
        view.pairs("train", label=f"{pid}-drive40")
    for split in ("test", "diag"):
        with pytest.raises(SplitLocked):
            view.pairs(split)


def test_the_exam_opens_only_test_splits(pid, monkeypatch):
    pts = _points(pid)
    _fake_captures(monkeypatch, pts)
    view = grid.GridView(pts, "exam")
    assert {k for *_, k in view.pairs("test", label=f"{pid}-drive40")} == {40}
    with pytest.raises(SplitLocked):
        view.pairs("train", label=f"{pid}-drive40")


def test_settings_must_share_their_signals(pid, monkeypatch):
    pts = _points(pid)
    _fake_captures(monkeypatch, pts)
    assert grid.check_shared(pts) == []
    _fake_captures(monkeypatch, pts, odd_one=f"{pid}-drive60")
    assert any("different signals" in p for p in grid.check_shared(pts))
    missing = [grid.Point(p.label, p.value, p.role, None if p.value == 20 else p.capture_id) for p in pts]
    assert any("no capture yet" in p for p in grid.check_shared(missing))
    with pytest.raises(grid.GridError, match="not captured"):
        grid.GridView(missing, "fit")


def test_latest_capture_per_label(pid, isolated_data_root):
    import json
    folder = isolated_data_root / "records" / "captures"
    folder.mkdir(parents=True, exist_ok=True)
    for cid, ref, t in [("cap_a", f"{pid}-drive0", "2026-12-01T00:00:00Z"),
                        ("cap_b", f"{pid}-drive0", "2026-12-02T00:00:00Z"),
                        ("cap_c", f"{pid}-b", "2026-12-03T00:00:00Z")]:
        (folder / f"{cid}.json").write_text(json.dumps({"id": cid, "created_utc": t,
                                                         "target": {"kind": "plugin", "ref": ref}}))
    assert grid.latest_captures([f"{pid}-drive0", f"{pid}-drive20"]) == {f"{pid}-drive0": "cap_b"}
