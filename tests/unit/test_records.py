import numpy as np
import pytest

from lab import records


def experiment(**over):
    rec = {
        "schema": "plugprint.experiment/1",
        "id": records.new_id("exp"),
        "created_utc": records.utc_now(),
        "code_version": "git:3f2a9c1",
        "target": {"kind": "benchmark", "ref": "B06", "version": "1", "provenance": "benchmark"},
        "render": {"sample_rate_hz": 48000, "block_size": 512, "mode": "offline",
                   "channels_in": 1, "channels_out": 1},
        "state": {"initial": "fresh", "reset_procedure": "new_instance"},
        "signals": [{"id": "s", "generator": "sine", "args": {}, "seed": None,
                     "input_sha256": "0" * 64, "output_sha256": "1" * 64, "split": "measure"}],
        "integrity": {"non_finite_samples": 0, "truncated": False},
    }
    rec.update(over)
    return rec


def test_valid_record_round_trip():
    rec = experiment()
    records.write_record(rec)
    assert records.read_record("experiments", rec["id"]) == rec


def test_schema_violation_rejected():
    with pytest.raises(records.RecordError):
        records.validate(experiment(state={"initial": "reset", "reset_procedure": "x"}))


def test_absolute_paths_rejected():
    rec = experiment(purpose="/" + "home/someone/file")
    with pytest.raises(records.RecordError):
        records.validate(rec)
    with pytest.raises(records.RecordError):
        records.resolve("/etc/passwd")
    with pytest.raises(records.RecordError):
        records.resolve("../outside")


def test_blob_store_is_content_addressed(isolated_data_root):
    x = np.sin(np.arange(1000) / 10).astype(np.float32)
    sha = records.put_audio(x, 48000)
    y, sr = records.get_audio(sha)
    assert sr == 48000 and np.array_equal(x, y)
    assert records.put_audio(x.copy(), 48000) == sha
    a = records.put_arrays({"h": np.arange(4.0)})
    assert np.array_equal(records.get_arrays(a)["h"], np.arange(4.0))
    assert records.relative(isolated_data_root / "blobs") == "blobs"


def test_data_root_cannot_be_inside_repository(monkeypatch):
    monkeypatch.setenv("PLUGPRINT_DATA", str(records.REPO_ROOT / "data"))
    with pytest.raises(records.RecordError):
        records.data_root()
