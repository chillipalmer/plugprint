"""Small recurrent model for stateful targets.

A GRU cell sees the input and its square. Two linear readouts of the state
give an even term and a gain on the input, plus a learned direct path:

    y = skip * x + x^2 * (w_even . h + b_even) + x * (w_gain . h + b_gain)

The gain readout suits level-dependent effects such as compressors; the even
term carries even harmonics and the DC they bring. Silence in gives silence
out whatever the state, so a clone cannot drift or hum on its own.
(Packages from before this readout used an additive term, w_add . h + b_add,
in place of the even one; they load and play as they were fitted.) Playback
is plain NumPy in float64, so packages load and render without the training
framework installed."""
from __future__ import annotations

import numpy as np

from .base import Model


READOUTS = ("even", "additive")


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


class RecurrentModel(Model):
    family = "recurrent"

    def __init__(self, sample_rate: int, w_ih, w_hh, b_ih, b_hh, w_out, b_out, skip, readout: str = "even"):
        super().__init__(sample_rate)
        if readout not in READOUTS:
            raise ValueError(f"unknown recurrent readout {readout!r}")
        self.readout = readout
        self.w_ih = np.asarray(w_ih, np.float64)      # (3H, 2): inputs x and x^2
        self.w_hh = np.asarray(w_hh, np.float64)      # (3H, H)
        self.b_ih = np.asarray(b_ih, np.float64)      # (3H,)
        self.b_hh = np.asarray(b_hh, np.float64)
        self.w_out = np.asarray(w_out, np.float64)    # (2, H): even (or additive) and gain readouts
        self.b_out = np.asarray(b_out, np.float64)    # (2,)
        self.skip = np.asarray(skip, np.float64)      # (1,)
        self.hidden = self.w_hh.shape[1]
        self.reset()

    def reset(self):
        self.h = np.zeros(self.hidden)

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        H = self.hidden
        feats = np.stack([x, x * x], axis=1)
        gi_all = feats @ self.w_ih.T + self.b_ih               # input contributions, (n, 3H)
        w_hh, b_hh = self.w_hh, self.b_hh
        h = self.h
        states = np.empty((len(x), H))
        for n in range(len(x)):
            gi = gi_all[n]
            gh = w_hh @ h + b_hh
            r = _sigmoid(gi[:H] + gh[:H])
            z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
            c = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            h = (1.0 - z) * c + z * h
            states[n] = h
        self.h = h
        ro = states @ self.w_out.T + self.b_out
        first = ro[:, 0] if self.readout == "additive" else x * x * ro[:, 0]
        return self.skip[0] * x + first + x * ro[:, 1]

    def config(self):
        return {"hidden": int(self.hidden), "cell": "gru", "readout": self.readout}

    def tensors(self):
        return {"w_ih": self.w_ih, "w_hh": self.w_hh, "b_ih": self.b_ih, "b_hh": self.b_hh,
                "w_out": self.w_out, "b_out": self.b_out, "skip": self.skip}

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        h = config["hidden"]
        shapes = {"w_ih": (3 * h, 2), "w_hh": (3 * h, h), "b_ih": (3 * h,), "b_hh": (3 * h,),
                  "w_out": (2, h), "b_out": (2,), "skip": (1,)}
        for k, s in shapes.items():
            if tensors[k].shape != s:
                raise ValueError(f"recurrent tensor {k} has shape {tensors[k].shape}, expected {s}")
        return cls(sample_rate, **{k: tensors[k] for k in shapes}, readout=config.get("readout", "additive"))
