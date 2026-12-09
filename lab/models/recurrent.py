"""Small recurrent model for stateful targets: GRU cell, linear readout, plus a
learned direct gain. Playback is plain NumPy in float64, so packages load and
render without the training framework installed."""
from __future__ import annotations

import numpy as np

from .base import Model


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


class RecurrentModel(Model):
    family = "recurrent"

    def __init__(self, sample_rate: int, w_ih, w_hh, b_ih, b_hh, w_out, b_out, skip):
        super().__init__(sample_rate)
        self.w_ih = np.asarray(w_ih, np.float64)      # (3H, 1)
        self.w_hh = np.asarray(w_hh, np.float64)      # (3H, H)
        self.b_ih = np.asarray(b_ih, np.float64)      # (3H,)
        self.b_hh = np.asarray(b_hh, np.float64)
        self.w_out = np.asarray(w_out, np.float64)    # (1, H)
        self.b_out = np.asarray(b_out, np.float64)    # (1,)
        self.skip = np.asarray(skip, np.float64)      # (1,)
        self.hidden = self.w_hh.shape[1]
        self.reset()

    def reset(self):
        self.h = np.zeros(self.hidden)

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        H = self.hidden
        gi_all = np.outer(x, self.w_ih[:, 0]) + self.b_ih      # input contributions, (n, 3H)
        w_hh, b_hh = self.w_hh, self.b_hh
        w_out = self.w_out[0]
        h = self.h
        y = np.empty(len(x))
        for n in range(len(x)):
            gi = gi_all[n]
            gh = w_hh @ h + b_hh
            r = _sigmoid(gi[:H] + gh[:H])
            z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
            c = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            h = (1.0 - z) * c + z * h
            y[n] = w_out @ h
        self.h = h
        return y + self.b_out[0] + self.skip[0] * x

    def config(self):
        return {"hidden": int(self.hidden), "cell": "gru"}

    def tensors(self):
        return {"w_ih": self.w_ih, "w_hh": self.w_hh, "b_ih": self.b_ih, "b_hh": self.b_hh,
                "w_out": self.w_out, "b_out": self.b_out, "skip": self.skip}

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        h = config["hidden"]
        shapes = {"w_ih": (3 * h, 1), "w_hh": (3 * h, h), "b_ih": (3 * h,), "b_hh": (3 * h,),
                  "w_out": (1, h), "b_out": (1,), "skip": (1,)}
        for k, s in shapes.items():
            if tensors[k].shape != s:
                raise ValueError(f"recurrent tensor {k} has shape {tensors[k].shape}, expected {s}")
        return cls(sample_rate, **{k: tensors[k] for k in shapes})
