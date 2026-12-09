"""Linear model: one FIR filter."""
from __future__ import annotations

import numpy as np

from .base import Model
from .dsp import StreamFIR


class FIRModel(Model):
    family = "fir"

    def __init__(self, sample_rate: int, h: np.ndarray):
        super().__init__(sample_rate)
        self.h = np.asarray(h, np.float64)
        self.reset()

    def reset(self):
        self._f = StreamFIR(self.h)

    def process_block(self, x):
        return self._f(np.asarray(x, np.float64))

    def config(self):
        return {"taps": int(len(self.h))}

    def tensors(self):
        return {"h": self.h}

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        if tensors["h"].shape != (config["taps"],):
            raise ValueError("FIR tensor shape does not match the manifest")
        return cls(sample_rate, tensors["h"])
