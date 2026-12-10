"""A run stopped after fitting resumes with the same capture and the saved fit."""
import pytest

from lab import records
from lab.pipeline import run


class Stop(Exception):
    pass


def test_stopped_run_resumes(isolated_data_root, monkeypatch):
    monkeypatch.setattr(records, "code_version", lambda: "git:0123456789")

    def stop_at_validation(msg):
        if msg == "test split":
            raise Stop

    with pytest.raises(Stop):
        run("benchmark", "B01", preset="quick", progress=stop_at_validation)
    seen = []
    report = run("benchmark", "B01", preset="quick", progress=seen.append)
    assert any(m.startswith("resuming with capture") for m in seen)
    assert any(m.startswith("resuming after round") for m in seen)
    assert not any(m.startswith("round 1:") for m in seen)      # no refit
    assert not any(m.startswith("integrity") for m in seen)      # no new measurement
    assert report["verdict"]["outcome"] == "pass"
    assert not list((isolated_data_root / "checkpoints").glob("*.json"))
