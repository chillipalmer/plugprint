"""Parallel Wiener-Hammerstein model: per branch, FIR -> 4x oversampled cubic
spline curve -> FIR, summed over branches."""
from __future__ import annotations

import numpy as np

from .base import Model
from .dsp import OVERSAMPLE, CubicCurve, StreamFIR, check_unit_knots, make_spec, make_stream


class WHModel(Model):
    family = "wiener_hammerstein"
    def __init__(self, sample_rate: int, branches: list[dict], oversampling: int = OVERSAMPLE,
                 os_filter: dict | None = None):
        """branches: dicts with a (pre FIR), coef (spline coefficients), r (spline range), b (post FIR).
        os_filter: the oversampler (see dsp.make_spec); None is the clean half-band cascade."""
        super().__init__(sample_rate)
        self.oversampling = int(oversampling)
        self.os_filter = None if os_filter is None else dict(os_filter)
        self.spec = make_spec(sample_rate, self.oversampling, self.os_filter)
        self.latency = self.spec.latency
        self.branches = [{"a": np.asarray(br["a"], float), "coef": np.asarray(br["coef"], float),
                          "r": float(br["r"]), "b": np.asarray(br["b"], float),
                          "knots": None if br.get("knots") is None else np.asarray(br["knots"], float)}
                         for br in branches]
        for br in self.branches:
            if br["knots"] is not None:
                check_unit_knots(br["knots"], len(br["coef"]))
        self.reset()

    def reset(self):
        self._chains = []
        for br in self.branches:
            curve = CubicCurve(br["coef"], br["r"], br["knots"])
            self._chains.append((StreamFIR(br["a"]), make_stream(self.spec, curve), StreamFIR(br["b"])))

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        y = np.zeros(len(x))
        for pre, nl, post in self._chains:
            y += post(nl(pre(x)))
        return y

    def config(self):
        return {"branches": [{"a_taps": len(b["a"]), "coefs": len(b["coef"]), "r": b["r"], "b_taps": len(b["b"]),
                              "adapted_knots": b["knots"] is not None}
                             for b in self.branches], "oversampling": self.oversampling,
                **({"os_filter": self.os_filter} if self.os_filter else {})}

    def variant(self, oversampling: int, os_filter: dict | None) -> "WHModel":
        """The same filters and curves played through another oversampler."""
        return WHModel(self.sample_rate, self.branches, oversampling, os_filter)

    def tensors(self):
        out = {}
        for i, b in enumerate(self.branches):
            out[f"b{i}.a"] = b["a"]
            out[f"b{i}.coef"] = b["coef"]
            out[f"b{i}.b"] = b["b"]
            if b["knots"] is not None:
                out[f"b{i}.knots"] = b["knots"]
        return out

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        branches = []
        for i, c in enumerate(config["branches"]):
            a, coef, b = tensors[f"b{i}.a"], tensors[f"b{i}.coef"], tensors[f"b{i}.b"]
            if a.shape != (c["a_taps"],) or coef.shape != (c["coefs"],) or b.shape != (c["b_taps"],):
                raise ValueError("Wiener-Hammerstein tensor shapes do not match the manifest")
            unit = None
            if c.get("adapted_knots"):
                unit = tensors[f"b{i}.knots"]
                if unit.shape != (c["coefs"] - 2,):
                    raise ValueError("Wiener-Hammerstein knot tensor does not match the manifest")
            branches.append({"a": a, "coef": coef, "r": c["r"], "b": b, "knots": unit})
        return cls(sample_rate, branches, int(config.get("oversampling", OVERSAMPLE)), config.get("os_filter"))
