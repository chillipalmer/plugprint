"""Small recurrent model for stateful targets.

A GRU cell sees the input and its square. Two linear readouts of the state
give an additive term and a gain on the input, plus a learned direct path:

    y = skip * x + w_add . (h - h_rest) + x * (w_gain . h + b_gain)

h_rest is the state the cell settles to in silence (from a zero state), so
silence in gives silence out once the state has settled: a clone cannot hum
or keep a DC offset on its own, yet the additive term still lets it shift
phase and ring like a filter. A one-pole high-pass at `dc_block_hz` on both
readout terms (not the direct path) keeps the clone from adding DC while
signal plays: a state that sits away from rest under a steady tone, or a
gain that follows the waveform, would otherwise give an offset. Earlier readouts load and play as they were
fitted: "additive" (w_add . h + b_add, which could drift) and "even"
(x^2 * (w . h + b), silent but unable to shift phase). Playback is plain
NumPy in float64, so packages load and render without the training
framework installed.

A knob-conditioned model (fitted on a settings grid) also sees the knob's
value c, scaled to 0..1 across the grid, as two more inputs: c and c * x.
One model then plays every setting of the knob, including settings it never
heard; `set_knob` picks the setting, and the rest state is worked out for
each value, since silence settles the cell differently at each setting.
With the "gain" form the knob also sets a learned input gain and output gain,
each exp(k0 + k1 c + k2 c^2): a drive knob is mostly a gain before the
nonlinearity, and a smooth gain law carries over to settings in between."""
from __future__ import annotations

import numpy as np

from .base import Model


READOUTS = ("rest", "even", "additive")
KNOB_FORMS = ("inputs", "gain")
REST_MAX_STEPS = 200_000
REST_TOL = 1e-12


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def gru_step_silent(h, w_hh, b_ih, b_hh):
    """One GRU step with zero input."""
    H = len(h)
    gh = w_hh @ h + b_hh
    r = _sigmoid(b_ih[:H] + gh[:H])
    z = _sigmoid(b_ih[H:2 * H] + gh[H:2 * H])
    c = np.tanh(b_ih[2 * H:] + r * gh[2 * H:])
    return (1.0 - z) * c + z * h


def silent_bias(w_ih, b_ih, knob: float | None):
    """The input bias the cell sees in silence: with a knob input, the
    knob's own constant contribution adds to it (c * x is zero)."""
    b = np.asarray(b_ih, np.float64)
    if knob is None:
        return b
    return b + np.asarray(w_ih, np.float64)[:, 2] * float(knob)


def rest_state(w_hh, b_ih, b_hh, h=None, max_steps: int = REST_MAX_STEPS, tol: float = REST_TOL):
    """The state a GRU settles to in silence, from `h` (default zero).
    Returns (state, settled)."""
    w_hh, b_ih, b_hh = (np.asarray(a, np.float64) for a in (w_hh, b_ih, b_hh))
    h = np.zeros(w_hh.shape[1]) if h is None else np.asarray(h, np.float64)
    for _ in range(max_steps):
        nxt = gru_step_silent(h, w_hh, b_ih, b_hh)
        if np.max(np.abs(nxt - h)) < tol:
            return nxt, True
        h = nxt
    return h, False


def dc_pole(hz: float, sample_rate: int) -> float:
    """Pole of the one-pole DC blocker y[n] = u[n] - u[n-1] + a y[n-1]."""
    return float(np.exp(-2 * np.pi * hz / sample_rate)) if hz > 0 else 0.0


class RecurrentModel(Model):
    family = "recurrent"

    def __init__(self, sample_rate: int, w_ih, w_hh, b_ih, b_hh, w_out, b_out, skip, readout: str = "rest",
                 dc_block_hz: float = 0.0, knob: dict | None = None, knob_gain=None):
        super().__init__(sample_rate)
        if readout not in READOUTS:
            raise ValueError(f"unknown recurrent readout {readout!r}")
        self.readout = readout
        self.dc_block_hz = float(dc_block_hz)
        self.w_ih = np.asarray(w_ih, np.float64)      # (3H, 2): inputs x and x^2 (+ c and c*x with a knob)
        self.w_hh = np.asarray(w_hh, np.float64)      # (3H, H)
        self.b_ih = np.asarray(b_ih, np.float64)      # (3H,)
        self.b_hh = np.asarray(b_hh, np.float64)
        self.w_out = np.asarray(w_out, np.float64)    # (2, H): additive (or even) and gain readouts
        self.b_out = np.asarray(b_out, np.float64)    # (2,)
        self.skip = np.asarray(skip, np.float64)      # (1,)
        self.hidden = self.w_hh.shape[1]
        self.conditioned = self.w_ih.shape[1] == 4
        if self.conditioned and readout != "rest":
            raise ValueError("a knob-conditioned model needs the rest readout")
        if self.conditioned != (knob is not None):
            raise ValueError("a knob-conditioned model needs its knob described, and only it")
        #: {"pid", "name", "low", "high", "value"}: the knob, the grid ends
        #: that scale it to 0..1, and the displayed value now playing.
        self.knob = dict(knob) if knob is not None else None
        form = (knob or {}).get("form", "inputs")
        if form not in KNOB_FORMS:
            raise ValueError(f"unknown knob form {form!r}")
        if (form == "gain") != (knob_gain is not None):
            raise ValueError("the gain knob form needs its gain law, and only it")
        self.knob_gain = np.asarray(knob_gain, np.float64) if knob_gain is not None else None   # (2, 3)
        self._rest: dict = {}
        self._set_rest()
        self.reset()

    @property
    def knob_c(self) -> float | None:
        """The knob value playing, scaled to 0..1 across the grid."""
        if self.knob is None:
            return None
        return knob_scale(self.knob["value"], self.knob["low"], self.knob["high"])

    def knob_gains(self) -> tuple[float, float]:
        """(input gain, output gain) at the knob value playing."""
        if self.knob_gain is None:
            return 1.0, 1.0
        c = self.knob_c
        g = np.exp(self.knob_gain @ np.array([1.0, c, c * c]))
        return float(g[0]), float(g[1])

    def set_knob(self, value: float) -> "RecurrentModel":
        """Play the setting at this displayed knob value (also between or
        just past the grid's values)."""
        if self.knob is None:
            raise ValueError("this model has no knob")
        self.knob["value"] = float(value)
        self._set_rest()
        self.reset()
        return self

    def _set_rest(self):
        c = self.knob_c
        if self.readout != "rest":
            self.h_rest = np.zeros(self.hidden)
            return
        if c not in self._rest:
            self._rest[c] = rest_state(self.w_hh, silent_bias(self.w_ih, self.b_ih, c), self.b_hh)[0]
        self.h_rest = self._rest[c]

    def reset(self):
        self.h = np.zeros(self.hidden)
        self.zi = np.zeros(1)          # DC blocker state

    @property
    def dc_pole(self) -> float:
        return dc_pole(self.dc_block_hz, self.sample_rate)

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        g_in, g_out = self.knob_gains()
        if self.knob_gain is not None:
            x = g_in * x
        H = self.hidden
        if self.conditioned:
            c = self.knob_c
            feats = np.stack([x, x * x, np.full_like(x, c), c * x], axis=1)
        else:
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
        if self.readout == "rest":
            shaped = (states - self.h_rest) @ self.w_out[0] + x * ro[:, 1]
            if self.dc_block_hz > 0:
                from scipy.signal import lfilter
                shaped, self.zi = lfilter([1.0, -1.0], [1.0, -self.dc_pole], shaped, zi=self.zi)
            return g_out * (self.skip[0] * x + shaped)
        if self.readout == "additive":
            first = ro[:, 0]
        else:
            first = x * x * ro[:, 0]
        return self.skip[0] * x + first + x * ro[:, 1]

    def config(self):
        out = {"hidden": int(self.hidden), "cell": "gru", "readout": self.readout,
               "dc_block_hz": self.dc_block_hz}
        if self.knob is not None:
            out["knob"] = dict(self.knob)
        return out

    def tensors(self):
        out = {"w_ih": self.w_ih, "w_hh": self.w_hh, "b_ih": self.b_ih, "b_hh": self.b_hh,
               "w_out": self.w_out, "b_out": self.b_out, "skip": self.skip}
        if self.knob_gain is not None:
            out["knob_gain"] = self.knob_gain
        return out

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        h = config["hidden"]
        knob = config.get("knob")
        shapes = {"w_ih": (3 * h, 4 if knob is not None else 2), "w_hh": (3 * h, h), "b_ih": (3 * h,), "b_hh": (3 * h,),
                  "w_out": (2, h), "b_out": (2,), "skip": (1,)}
        if (knob or {}).get("form") == "gain":
            shapes["knob_gain"] = (2, 3)
        for k, s in shapes.items():
            if tensors[k].shape != s:
                raise ValueError(f"recurrent tensor {k} has shape {tensors[k].shape}, expected {s}")
        if set(tensors) != set(shapes):
            raise ValueError(f"recurrent tensors {sorted(tensors)} do not match {sorted(shapes)}")
        return cls(sample_rate, **{k: tensors[k] for k in shapes}, readout=config.get("readout", "additive"),
                   dc_block_hz=config.get("dc_block_hz", 0.0), knob=knob)


def knob_scale(value: float, low: float, high: float) -> float:
    """A displayed knob value scaled to 0..1 between the grid's ends."""
    return (float(value) - float(low)) / (float(high) - float(low))
