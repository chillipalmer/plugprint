"""A linear-phase filter that reports its latency at its centre puts energy
before that point. A linear clone must start early enough to include it."""
import numpy as np
import pytest
from scipy.signal import firwin, lfilter

from lab.measure import PRE_RING_ENERGY, pre_ring_start
from lab.render.base import TargetRef

TAPS = 129                     # linear phase, centre (reported latency) at 64


class _Inst:
    reported_latency = TAPS // 2

    def __init__(self, h):
        self.h, self.zi = h, np.zeros(len(h) - 1)

    def process_block(self, x):
        y, self.zi = lfilter(self.h, [1.0], np.asarray(x, np.float64), zi=self.zi)
        return y.astype(np.float32)


class LinearPhaseBackend:
    target = TargetRef("benchmark", "linear-phase-test", "1", "benchmark")

    def new_instance(self, sample_rate):
        # a gentle tilt: low-pass in parallel with a scaled dry path, all linear phase
        lp = firwin(TAPS, 3000.0, fs=sample_rate)
        dry = np.zeros(TAPS); dry[TAPS // 2] = 1.0
        return _Inst(0.6 * dry + 0.5 * lp)


def test_pre_ring_start_moves_only_for_early_energy():
    h = np.zeros(400); h[200] = 1.0
    assert pre_ring_start(h, 200) == 200
    h[150] = 1e-3                       # -60 dB, well above the allowance
    assert pre_ring_start(h, 200) == 150
    h2 = np.zeros(400); h2[200] = 1.0; h2[190] = np.sqrt(PRE_RING_ENERGY) * 0.5
    assert pre_ring_start(h2, 200) == 200
    h3 = np.zeros(400); h3[200] = 1.0; h3[10] = 1.0   # outside the search window
    assert pre_ring_start(h3, 200) == 200


@pytest.mark.slow
def test_linear_phase_target_passes():
    from lab.pipeline import run
    rep = run("benchmark", "linear-phase-test", preset="quick", budget_s=900, backend=LinearPhaseBackend())
    assert rep["verdict"]["outcome"] == "pass", rep["verdict"]
    lat = next(c for c in rep["checks"] if c["name"] == "alignment_samples")
    assert lat["value"] < TAPS // 2
