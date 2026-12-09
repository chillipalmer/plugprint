"""Common model interface."""
from __future__ import annotations

import numpy as np


class Model:
    family = ""
    #: internal delay in samples between input and the matching output
    latency = 0
    oversampling = 1

    def __init__(self, sample_rate: int):
        self.sample_rate = int(sample_rate)

    def reset(self) -> None:
        raise NotImplementedError

    def process_block(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def process(self, x: np.ndarray, block: int = 4096) -> np.ndarray:
        """Render a whole signal from a fresh state."""
        self.reset()
        x = np.asarray(x, np.float64)
        return np.concatenate([self.process_block(x[i:i + block]) for i in range(0, len(x), block)] or
                              [np.zeros(0)])

    def config(self) -> dict:
        raise NotImplementedError

    def tensors(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    @classmethod
    def from_parts(cls, sample_rate: int, config: dict, tensors: dict[str, np.ndarray]) -> "Model":
        raise NotImplementedError


def model_from_parts(family: str, sample_rate: int, config: dict, tensors: dict) -> Model:
    from . import FAMILIES
    return FAMILIES[family].from_parts(sample_rate, config, tensors)
