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


def test_wiener_hammerstein_with_adapted_knots_round_trips():
    from lab.models import WHModel, dsp
    rng = np.random.default_rng(2)
    r = 1.5
    unit = dsp.warped_unit_knots(24) ** 3          # any strictly rising set from -1 to 1
    t = dsp.knots(24, r, unit)
    br = {"a": np.r_[1.0, 0.1], "coef": np.clip(2 * np.linspace(-r, r, 24), -0.7, 0.7), "r": r,
          "b": np.r_[1.0, -0.2], "knots": unit}
    m = WHModel(48000, [br])
    man = save_package(m, capture=capture())
    assert man["config"]["branches"][0]["adapted_knots"]
    _, m2 = load_package(man["id"])
    np.testing.assert_array_equal(m2.branches[0]["knots"], unit)
    x = 0.5 * rng.standard_normal(3000)
    assert np.array_equal(m.process(x), m2.process(x))
    assert len(t) == 24 + 4


def test_every_model_family_can_be_packaged():
    from lab.models import FAMILIES
    schema = json.loads((records.SCHEMA_DIR / "model_package.schema.json").read_text())
    assert set(FAMILIES) == set(schema["properties"]["family"]["enum"])


def test_bias_curve_round_trips():
    from lab.models import BiasCurveModel, dsp
    t = dsp.knots(16, 2.0)
    g = np.array([t[j + 1:j + 4].mean() for j in range(16)])
    m = BiasCurveModel(48000, power=1, attack_s=0.01, release_s=0.05, delay=3, r=2.0, curve=np.tanh(g),
                       level_lo=0.0, level_hi=1.0, bias=np.linspace(0, 0.3, 6), offset=np.zeros(6),
                       oversampling=2)
    man = save_package(m, capture=capture())
    _, m2 = load_package(man["id"])
    x = 0.5 * np.random.default_rng(3).standard_normal(3000)
    assert np.array_equal(m.process(x), m2.process(x))
