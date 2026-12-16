"""Render consistency rows: block-size and process-mode differences are
found, identical renders pass, and targets without a real-time mode say so."""
from dataclasses import dataclass

import numpy as np

from lab import consistency
from lab.render.base import TargetRef
from lab.render.benchmark_backend import BenchmarkBackend


class _Inst:
    reported_latency = 0

    def __init__(self, small_gain, mode_gain):
        self.small_gain, self.mode_gain = small_gain, mode_gain

    def process_block(self, block):
        g = self.mode_gain * (self.small_gain if len(block) <= 64 else 1.0)
        return np.tanh(2.0 * block) * g


@dataclass
class _Fake:
    target: TargetRef = TargetRef("plugin", "fake", "1", "benchmark")
    small_gain: float = 1.0
    realtime_gain: float = 1.0
    mode: str = "offline"

    def new_instance(self, sample_rate):
        return _Inst(self.small_gain, self.realtime_gain if self.mode == "realtime" else 1.0)


def _rows(res):
    return {r["name"]: r for r in res["rows"]}


def test_identical_renders_pass():
    res = consistency.check(_Fake(), fs=16000)
    assert res["consistent"] and res["repeat_null_db"] is None and res["limit_db"] == -100.0
    assert all(r["passed"] and r["null_db"] is None for r in res["rows"])


def test_block_and_mode_differences_are_found():
    rows = _rows(consistency.check(_Fake(small_gain=0.99), fs=16000))
    assert not rows["block_small"]["passed"] and rows["block_large"]["passed"]
    assert rows["mode_realtime"]["passed"]
    rows = _rows(consistency.check(_Fake(realtime_gain=0.9), fs=16000))
    assert not rows["mode_realtime"]["passed"]
    assert -21.0 < rows["mode_realtime"]["null_db"] < -19.0


def test_benchmarks_offer_no_realtime_mode():
    rows = _rows(consistency.check(BenchmarkBackend("B01"), fs=48000))
    assert rows["mode_realtime"] == {"name": "mode_realtime", "what": "real-time mode against offline, block 512",
                                     "applicable": False, "reason": "not offered by this target"}
    assert rows["block_small"]["passed"]
