"""Rendering files through a target, and preparing ABX pairs."""
import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf

from lab import cli
from lab.render import open_backend, render

_spec = importlib.util.spec_from_file_location("abx", Path(__file__).parents[2] / "tools" / "abx.py")
abx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(abx)


def test_render_file_matches_a_direct_render(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGPRINT_DATA", str(tmp_path / "data"))
    rng = np.random.default_rng(1)
    x = (0.2 * rng.standard_normal(48000)).astype(np.float32)
    sf.write(tmp_path / "in.wav", np.stack([x, x], axis=1), 48000, subtype="FLOAT")
    assert cli.main(["-q", "render", "B04", str(tmp_path / "in.wav"), str(tmp_path / "out.wav")]) == 0
    y, sr = sf.read(tmp_path / "out.wav", dtype="float32")
    assert sr == 48000 and len(y) == len(x)
    want = render(open_backend("benchmark", "B04"), x).output
    assert np.allclose(y, want, atol=1e-6)


def test_abx_pairs_are_aligned_and_level_matched():
    rng = np.random.default_rng(2)
    t = 0.3 * rng.standard_normal(48000)
    c = np.concatenate([np.zeros(5), t[:-5]]) * 1.2
    a, b, info = abx.prepare(t, c)
    assert info["lag_samples"] == -5
    assert abs(info["level_diff_db"] - 20 * np.log10(1.2)) < 0.01
    assert len(a) == len(b) and info["null_db"] < -60
    assert max(np.max(np.abs(a)), np.max(np.abs(b))) <= 10 ** (-1 / 20) + 1e-9


def test_abx_page_hides_which_file_is_which(tmp_path):
    rng = np.random.default_rng(3)
    t = 0.1 * rng.standard_normal(24000)
    sf.write(tmp_path / "t.wav", t, 48000, subtype="FLOAT")
    sf.write(tmp_path / "c.wav", t * 0.9, 48000, subtype="FLOAT")
    (tmp_path / "pairs.json").write_text('[{"name": "Noise", "target": "t.wav", "clone": "c.wav"}]')
    assert abx.main([str(tmp_path / "pairs.json"), str(tmp_path / "out"), "--seed", "4"]) == 0
    page = (tmp_path / "out" / "index.html").read_text()
    assert "target" not in page and "clone" not in page and "/*DATA*/" not in page
    assert (tmp_path / "out" / "key.json").exists()
