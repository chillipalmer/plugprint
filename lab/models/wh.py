"""Parallel Wiener-Hammerstein model: per branch, FIR -> 4x oversampled cubic
spline curve -> FIR, summed over branches."""
from __future__ import annotations

import numpy as np

from .base import Model
from .dsp import OVERSAMPLE, CubicCurve, OversamplerSpec, StreamFIR, StreamOversampler


class WHModel(Model):
    family = "wiener_hammerstein"
    def __init__(self, sample_rate: int, branches: list[dict], oversampling: int = OVERSAMPLE):
        """branches: dicts with a (pre FIR), coef (spline coefficients), r (spline range), b (post FIR)."""
        super().__init__(sample_rate)
        self.oversampling = int(oversampling)
        self.spec = OversamplerSpec(sample_rate, self.oversampling)
        self.latency = self.spec.latency
        self.branches = [{"a": np.asarray(br["a"], float), "coef": np.asarray(br["coef"], float),
                          "r": float(br["r"]), "b": np.asarray(br["b"], float)} for br in branches]
        self.reset()

    def reset(self):
        self._chains = []
        for br in self.branches:
            curve = CubicCurve(br["coef"], br["r"])
            self._chains.append((StreamFIR(br["a"]), StreamOversampler(self.spec, curve), StreamFIR(br["b"])))

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        y = np.zeros(len(x))
        for pre, nl, post in self._chains:
            y += post(nl(pre(x)))
        return y

    def config(self):
        return {"branches": [{"a_taps": len(b["a"]), "coefs": len(b["coef"]), "r": b["r"], "b_taps": len(b["b"])}
                             for b in self.branches], "oversampling": self.oversampling}

    def tensors(self):
        out = {}
        for i, b in enumerate(self.branches):
            out[f"b{i}.a"] = b["a"]
            out[f"b{i}.coef"] = b["coef"]
            out[f"b{i}.b"] = b["b"]
        return out

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        branches = []
        for i, c in enumerate(config["branches"]):
            a, coef, b = tensors[f"b{i}.a"], tensors[f"b{i}.coef"], tensors[f"b{i}.b"]
            if a.shape != (c["a_taps"],) or coef.shape != (c["coefs"],) or b.shape != (c["b_taps"],):
                raise ValueError("Wiener-Hammerstein tensor shapes do not match the manifest")
            branches.append({"a": a, "coef": coef, "r": c["r"], "b": b})
        return cls(sample_rate, branches, int(config.get("oversampling", OVERSAMPLE)))
