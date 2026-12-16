"""The private catalogue: anonymous ids, settings, the name denylist and the
record check. No plugin is loaded; effect lists are given directly."""
import json

import pytest

from lab import catalogue, cli

FX = [{"name": "Shiny Squeeze", "vendor": "Acmeish Audio", "version": "2.1"},
      {"name": "Shiny Squeeze Mono", "vendor": "Acmeish Audio", "version": "2.1"}]


def _add(tmp_path, index=0, category="optical compressor", **kw):
    bundle = tmp_path / "plugs" / "Shiny Squeeze.vst3"
    bundle.mkdir(parents=True, exist_ok=True)
    return catalogue.add(bundle, category, index, effects=FX, **kw), bundle


def test_ids_count_up_and_names_are_denied(tmp_path, isolated_data_root):
    pid, _ = _add(tmp_path)
    pid2, _ = _add(tmp_path, index=1, extra_names=["Squeezer", "SQ"])
    assert (pid, pid2) == ("P001", "P002")
    denied = (isolated_data_root / "privacy" / "names.txt").read_text().splitlines()
    assert denied == ["Shiny Squeeze", "Acmeish Audio", "Shiny Squeeze Mono", "Squeezer"]  # "SQ" too short
    assert catalogue.check() == []


def test_same_class_twice_and_bad_category_are_refused(tmp_path):
    _add(tmp_path)
    with pytest.raises(catalogue.CatalogueError, match="already catalogued as P001"):
        _add(tmp_path)
    with pytest.raises(catalogue.CatalogueError, match="category"):
        _add(tmp_path, index=1, category="Made By Acmeish!")


def test_settings_resolve_and_defaults_are_fixed(tmp_path):
    pid, bundle = _add(tmp_path)
    catalogue.set_setting(f"{pid}-b", ["Peak Reduction=63"], ["7=0.25"], "about 6 dB on loud music")
    assert catalogue.resolve(f"{pid}-a")["texts"] == []
    b = catalogue.resolve(f"{pid}-b")
    assert b == {"bundle": str(bundle.resolve()), "class_index": 0, "texts": ["Peak Reduction=63"],
                 "values": ["7=0.25"], "category": "optical compressor"}
    with pytest.raises(catalogue.CatalogueError, match="defaults"):
        catalogue.set_setting(f"{pid}-a", ["x=1"])
    with pytest.raises(catalogue.CatalogueError, match="no setting c"):
        catalogue.resolve(f"{pid}-c")
    with pytest.raises(catalogue.CatalogueError, match="not a catalogue label"):
        catalogue.resolve("comp-b")


def test_check_finds_names_and_paths_in_records(tmp_path, isolated_data_root):
    pid, bundle = _add(tmp_path)
    rec = isolated_data_root / "reports" / "rep_x.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"target": f"{pid}-b"}))
    assert catalogue.check() == []
    rec.write_text(json.dumps({"target": f"{pid}-b", "note": "the acmeish audio one"}))
    assert any("rep_x.json" in p for p in catalogue.check())
    rec.write_text(json.dumps({"where": str(bundle.resolve())}))
    assert any("rep_x.json" in p for p in catalogue.check())
    # a name dropped from the denylist is reported
    rec.unlink()
    (isolated_data_root / "privacy" / "names.txt").write_text("Shiny Squeeze\n")
    assert catalogue.check() == ["P001: a name is missing from the name denylist"]


def test_cli_fills_in_bundle_and_settings(tmp_path, monkeypatch):
    pid, bundle = _add(tmp_path)
    catalogue.set_setting(f"{pid}-b", ["Gain=3"])
    seen = {}

    def fake_effects(b):
        seen["bundle"] = str(b)
        raise SystemExit("stop here")
    monkeypatch.setattr("lab.render.plugin_backend.list_effects", fake_effects)
    with pytest.raises(SystemExit, match="stop here"):
        cli.main(["-q", "measure", f"plugin:{pid}-b"])
    assert seen["bundle"] == str(bundle.resolve())
    with pytest.raises(SystemExit, match="P009 is not in the catalogue"):
        cli.main(["-q", "measure", "plugin:P009-a"])
