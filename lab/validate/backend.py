"""Render backend wrapping a model, so a clone is measured exactly like its target."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..models.base import Model
from ..render.base import TargetRef


class _Instance:
    def __init__(self, model: Model, declared: int, delay: int):
        self.model = model
        model.reset()
        self.reported_latency = declared
        self.hist = np.zeros(delay)

    def process_block(self, block):
        y = self.model.process_block(np.asarray(block, np.float32).astype(np.float64))
        if len(self.hist):
            buf = np.concatenate([self.hist, y])
            self.hist = buf[len(y):]
            y = buf[:len(y)]
        return y.astype(np.float32)


class ModelBackend:
    """Fresh model instance per render, presented as a plugin would be: it
    declares `declared` samples of latency and delays its output by `delay`
    extra samples (see lab.package.clone_latency), so the clone is a drop-in
    replacement for its target."""

    def __init__(self, factory: Callable[[], Model], declared: int, delay: int, ref: str, provenance: str):
        self.factory = factory
        probe = factory()
        self.sample_rate = probe.sample_rate
        self.declared = int(declared)
        self.delay = int(delay)
        self.target = TargetRef("model", ref, "1", provenance)

    def new_instance(self, sample_rate: int):
        if sample_rate != self.sample_rate:
            raise ValueError(f"model is valid at {self.sample_rate} Hz only")
        return _Instance(self.factory(), self.declared, self.delay)
