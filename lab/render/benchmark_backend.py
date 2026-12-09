"""In-process render backend for the benchmark processors."""
from __future__ import annotations

from benchmarks import api

from .base import TargetRef


class BenchmarkBackend:
    def __init__(self, ref: str):
        if ref not in api.available():
            raise KeyError(f"unknown benchmark {ref!r}")
        self.target = TargetRef("benchmark", ref, api.version(ref), "benchmark")

    def new_instance(self, sample_rate: int):
        return api.create(self.target.ref, sample_rate)


def available() -> list[str]:
    return api.available()
