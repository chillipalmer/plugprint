"""The repeatability floor ignores a faint noise floor that is seeded afresh
for each instance, but still finds real randomness."""
from dataclasses import dataclass

import numpy as np

from lab.measure import MeasureConfig, measure
from lab.render.base import TargetRef

_SEED = iter(range(10 ** 6))


class _Inst:
    reported_latency = 0

    def __init__(self, noise_dbfs):
        self.rng = np.random.default_rng(next(_SEED))
        self.noise = 10 ** (noise_dbfs / 20)

    def process_block(self, block):
        return (np.tanh(1.5 * block) + self.noise * self.rng.standard_normal(len(block))).astype(np.float32)


@dataclass
class _Noisy:
    noise_dbfs: float
    target: TargetRef = TargetRef("benchmark", "noisy", "1", "benchmark")

    def new_instance(self, sample_rate):
        return _Inst(self.noise_dbfs)


def test_faint_seeded_noise_is_not_randomness():
    m = measure(_Noisy(-120.0), MeasureConfig.preset("quick"))
    assert -100.0 < m.floor_db < -60.0


def test_audible_noise_is_still_randomness():
    m = measure(_Noisy(-50.0), MeasureConfig.preset("quick"))
    assert m.floor_db > -60.0
