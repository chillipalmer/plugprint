import json

import numpy as np
import pytest

from lab import records
from lab.models import FIRModel
from lab.package import PackageError, export_package, load_package, save_package


def capture(provenance="benchmark"):
    return {"id": "cap_test1", "target": {"kind": "benchmark", "ref": "B03", "version": "1",
                                          "provenance": provenance},
            "profile": {"latency_samples": 0}}


def test_round_trip_is_bit_exact():
    m = FIRModel(48000, np.random.default_rng(0).standard_normal(64))
    man = save_package(m, capture=capture())
    _, m2 = load_package(man["id"])
    x = np.random.default_rng(1).standard_normal(3000)
    assert np.array_equal(m.process(x), m2.process(x))


def test_tampered_weights_are_refused(isolated_data_root):
    man = save_package(FIRModel(48000, np.ones(8)), capture=capture())
    w = isolated_data_root / "models" / man["id"] / "weights.safetensors"
    data = bytearray(w.read_bytes())
    data[-1] ^= 1
    w.write_bytes(bytes(data))
    with pytest.raises(PackageError):
        load_package(man["id"])


def test_manifest_shape_mismatch_is_refused(isolated_data_root):
    man = save_package(FIRModel(48000, np.ones(8)), capture=capture())
    p = isolated_data_root / "models" / man["id"] / "model.json"
    doc = json.loads(p.read_text())
    doc["tensors"]["h"] = [9]
    p.write_text(json.dumps(doc))
    with pytest.raises(PackageError):
        load_package(man["id"])


def test_sample_rate_checked():
    man = save_package(FIRModel(48000, np.ones(8)), capture=capture())
    with pytest.raises(PackageError):
        load_package(man["id"], sample_rate=44100)


def test_third_party_export_refused_without_override(tmp_path):
    man = save_package(FIRModel(48000, np.ones(8)), capture=capture("third_party"))
    with pytest.raises(PackageError):
        export_package(man["id"], tmp_path / "out")
    assert export_package(man["id"], tmp_path / "out", allow_third_party=True).is_dir()


def test_export_into_repository_refused():
    man = save_package(FIRModel(48000, np.ones(8)), capture=capture())
    with pytest.raises(PackageError):
        export_package(man["id"], records.REPO_ROOT / "exports")
