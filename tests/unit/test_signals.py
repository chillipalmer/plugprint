import numpy as np
import pytest

from lab.signals import coherent_bin, generate, level_stats


@pytest.mark.parametrize("gen,args,seed", [
    ("pink_noise", {"seconds": 0.5, "peak_dbfs": -18.0}, 3),
    ("synth_music", {"seconds": 1.0, "peak_dbfs": -6.0, "voice": "b"}, 4),
    ("transients", {"seconds": 1.0, "peak_dbfs": -3.0}, 5),
    ("level_walk_noise", {"seconds": 1.0, "low_dbfs": -40.0, "high_dbfs": -6.0}, 6),
    ("noise", {"seconds": 0.5, "rms_dbfs": -20.0, "kind": "laplace"}, 7),
])
def test_seeded_generators_are_reproducible(gen, args, seed):
    a = generate("a", gen, args, seed).samples
    b = generate("b", gen, args, seed).samples
    c = generate("c", gen, args, seed + 1).samples
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.dtype == np.float32 and np.max(np.abs(a)) <= 1.0


def test_seeded_generator_requires_seed():
    with pytest.raises(ValueError):
        generate("a", "pink_noise", {"seconds": 0.1, "peak_dbfs": -18.0})


def test_peak_level_calibration():
    s = generate("s", "sine", {"freq": 997.0, "samples": 48000, "peak_dbfs": -6.0}).samples
    assert abs(level_stats(s)["peak_dbfs"] + 6.0) < 0.01
    assert abs(level_stats(s)["crest_db"] - 3.0103) < 0.01
    sw = generate("w", "exp_sweep", {"f0": 20.0, "f1": 20000.0, "seconds": 1.0, "peak_dbfs": -18.0}).samples
    assert abs(level_stats(sw)["peak_dbfs"] + 18.0) < 0.01


def test_coherent_bins_are_odd_and_near():
    for f in (20.0, 1000.0, 19000.0):
        k = coherent_bin(f, 16384)
        assert k % 2 == 1 and abs(k * 48000 / 16384 - f) < 48000 / 16384 * 1.01
