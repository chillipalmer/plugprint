"""Render interface to the benchmark processors.

This is the only module the lab may import from benchmarks/. It mirrors what a
plugin host offers: create an instance at a sample rate, feed it blocks, and
read the latency it reports. Nothing about a processor's internals or ground
truth is exposed here.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from .processors.core import PROCESSORS

_REGISTRY = Path(__file__).with_name("registry.yaml")


@lru_cache(maxsize=1)
def _registry() -> dict:
    return yaml.safe_load(_REGISTRY.read_text(encoding="utf-8"))


def available() -> list[str]:
    return sorted(_registry())


def version(ref: str) -> str:
    return str(_registry()[ref]["version"])


class Instance:
    """One fresh processor instance. Mono float32 in, mono float32 out."""

    def __init__(self, ref: str, sample_rate: int):
        if ref not in PROCESSORS:
            raise KeyError(f"unknown benchmark {ref!r}")
        self.ref = ref
        self.sample_rate = int(sample_rate)
        self._proc = PROCESSORS[ref](self.sample_rate)
        reported = _registry()[ref].get("reported_latency")
        self.reported_latency = None if reported is None else int(reported)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float32).astype(np.float64)
        return self._proc.process(x).astype(np.float32)


def create(ref: str, sample_rate: int) -> Instance:
    return Instance(ref, sample_rate)
