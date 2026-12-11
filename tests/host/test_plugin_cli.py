"""The command line against the self-test plugin: settings, a quick capture,
and moving that capture to another data root where it is fitted and
validated without the plugin."""
import json
import os

import pytest

from lab import cli, records
from lab.render import plugin_backend as pb

from .test_plugin_host import BUNDLE, pytestmark  # noqa: F401  (same skip rule)


def test_params_show_display_text_and_read_text_back():
    chosen, shown = pb.resolve_settings(BUNDLE, 0, texts=["trim=0.75"], values=["Fault=0"])
    assert chosen == {0: pytest.approx(0.75), 1: 0.0}
    trim = pb.find_param(shown, "Trim")
    assert trim["value"] == pytest.approx(0.75) and trim["display"]


def test_unknown_parameter_is_refused():
    with pytest.raises(ValueError, match="no parameter"):
        pb.resolve_settings(BUNDLE, 0, texts=["Nonexistent=1"])


def test_capture_moves_between_data_roots(tmp_path, monkeypatch, capsys):
    a, b = tmp_path / "mac", tmp_path / "cloud"
    monkeypatch.setenv("PLUGPRINT_DATA", str(a))
    assert cli.main(["-q", "measure", "plugin:st04", "--preset", "quick", "--bundle", str(BUNDLE),
                     "--class", "0", "--set", "Trim=0.75"]) == 0
    cap_id = capsys.readouterr().out.split()[0]
    settings = json.loads((a / "targets" / "st04.json").read_text())
    assert settings["params"] == {"0": pytest.approx(0.75)}
    # the bundle path is in no record or settings file
    for root, _, files in os.walk(a):
        for f in files:
            if f.endswith(".json"):
                assert str(BUNDLE) not in open(os.path.join(root, f), encoding="utf-8").read()
    # the same label with other settings is refused
    with pytest.raises(SystemExit, match="other settings"):
        cli.main(["-q", "measure", "plugin:st04", "--preset", "quick", "--bundle", str(BUNDLE),
                  "--set", "Trim=0.25"])
    assert cli.main(["pack", cap_id, str(tmp_path)]) == 0
    archive = tmp_path / f"{cap_id}.tar"
    capsys.readouterr()

    monkeypatch.setenv("PLUGPRINT_DATA", str(b))
    assert cli.main(["unpack", str(archive)]) == 0
    assert capsys.readouterr().out.strip() == cap_id
    assert (b / "targets" / "st04.json").exists()
    assert cli.main(["-q", "fit", cap_id, "--quick", "--budget", "300"]) == 0
    model_id = capsys.readouterr().out.strip()
    assert cli.main(["-q", "validate", cap_id, model_id]) == 0
    assert "st04: PASS" in capsys.readouterr().out
    assert records.data_root() == b.resolve()
