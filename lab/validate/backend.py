"""Render backend wrapping a model, so a clone is measured exactly like its target."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..models.base import Model
from ..render.base import TargetRef


class _Instance:
    def __init__(self, model: Model, pad: int):
        self.model = model
        model.reset()
        self.reported_latency = model.latency + pad
        self.hist = np.zeros(pad)

    def process_block(self, block):
        y = self.model.process_block(np.asarray(block, np.float32).astype(np.float64))
        if len(self.hist):
            buf = np.concatenate([self.hist, y])
            self.hist = buf[len(y):]
            y = buf[:len(y)]
        return y.astype(np.float32)


class ModelBackend:
    """Fresh model instance per render; padded to the target's latency when the
    model's own latency is shorter, so the clone is a drop-in replacement."""

    def __init__(self, factory: Callable[[], Model], target_latency: int, ref: str, provenance: str):
        self.factory = factory
        probe = factory()
        self.sample_rate = probe.sample_rate
        self.pad = max(0, int(target_latency) - probe.latency)
        self.target = TargetRef("model", ref, "1", provenance)

    def new_instance(self, sample_rate: int):
        if sample_rate != self.sample_rate:
            raise ValueError(f"model is valid at {self.sample_rate} Hz only")
        return _Instance(self.factory(), self.pad)
