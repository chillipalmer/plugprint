"""Lookahead gain: a feed-forward gain computer whose output is smoothed in
the gain domain, applied to a delayed copy of the input. Limiters and
compressors that see the signal before it plays (lookahead) are built this
way; with no lookahead it is a plain feed-forward compressor.

    p[n] = max |x[n - w .. n]|           (w = window, 0 or the lookahead)
    L[n] = 20 * log10(p[n])              (dB, clipped to the fitted range)
    G[n] = B(L[n]) . c                   (cubic spline in level: the static gain,
                                          or 10^(B(L[n]) . c / 20) when held in dB)
    g[n] = G[n] if a == 0 and G[n] < g[n-1]
           else k * g[n-1] + (1 - k) * G[n],  k = attack if G[n] < g[n-1] else release
    y[n] = g[n] * x[n - d]               (d = lookahead; the model's latency)

Everything is plain arrays, played back in float64.
"""
from __future__ import annotations

import numpy as np

from .base import Model
from .dynamic import LEVEL_FLOOR_DB, check_level_unit, level_knots, smoothing

MAX_LOOKAHEAD = 4096
#: The static gain is held to 0 .. GAIN_MAX (+24 dB): a gain computer never
#: inverts the signal, and no real one adds more make-up gain than that.
GAIN_MAX = 16.0
GAIN_MAX_DB = 20.0 * np.log10(GAIN_MAX)


def peak_levels(x: np.ndarray, window: int, hist: np.ndarray | None = None) -> np.ndarray:
    """Level in dB of the largest |x| over each sample and the `window`
    samples before it; `hist` holds the `window` samples before x."""
    a = np.abs(np.asarray(x, np.float64))
    if window:
        prev = np.zeros(window) if hist is None else np.abs(hist)
        a = np.lib.stride_tricks.sliding_window_view(np.concatenate([prev, a]), window + 1).max(axis=1)
    return 20.0 * np.log10(np.maximum(a, 10 ** (LEVEL_FLOOR_DB / 20.0)))


def gain_basis(lvl: np.ndarray, ke: int, lo: float, hi: float, unit=None):
    from scipy.interpolate import BSpline
    return BSpline.design_matrix(np.clip(lvl, lo, hi), level_knots(ke, lo, hi, unit), 3)


def smooth_gain(G: np.ndarray, att: float, rel: float, g0: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Attack/release smoothing of a gain trajectory. Attack applies while
    the static gain is below the smoothed one (gain falling). Returns the
    smoothed gain, the per-sample coefficient used, and the last state."""
    Gl = G.tolist()
    out = [0.0] * len(Gl)
    ks = [0.0] * len(Gl)
    g = g0
    for i, v in enumerate(Gl):
        k = att if v < g else rel
        g = k * g + (1.0 - k) * v
        out[i] = g
        ks[i] = k
    return np.asarray(out), np.asarray(ks), g


def static_gain_values(s: np.ndarray, gain_db: bool) -> np.ndarray:
    """The spline's values as a gain, held to 0 .. GAIN_MAX."""
    return 10 ** (np.minimum(s, GAIN_MAX_DB) / 20) if gain_db else np.clip(s, 0.0, GAIN_MAX)


class LookaheadGainModel(Model):
    family = "lookahead_gain"

    def __init__(self, sample_rate: int, *, lookahead: int, window: int, attack_s: float, release_s: float,
                 level_lo: float, level_hi: float, coef: np.ndarray, level_unit: np.ndarray | None = None,
                 gain_db: bool = False):
        super().__init__(sample_rate)
        if not 0 <= int(lookahead) <= MAX_LOOKAHEAD or not 0 <= int(window) <= MAX_LOOKAHEAD:
            raise ValueError("lookahead and window must be 0 to 4096 samples")
        self.lookahead, self.window = int(lookahead), int(window)
        self.attack_s, self.release_s = float(attack_s), float(release_s)
        self.att = smoothing(self.attack_s, sample_rate)
        self.rel = smoothing(self.release_s, sample_rate)
        self.level_lo, self.level_hi = float(level_lo), float(level_hi)
        self.coef = np.asarray(coef, np.float64).ravel()
        self.level_unit = None if level_unit is None else np.asarray(level_unit, np.float64)
        if self.level_unit is not None:
            check_level_unit(self.level_unit, len(self.coef))
        self.gain_db = bool(gain_db)
        self.latency = self.lookahead
        self.reset()

    def reset(self):
        self._g = 1.0
        self._xhist = np.zeros(self.lookahead)
        self._whist = np.zeros(self.window)

    def static_gain(self, lvl: np.ndarray) -> np.ndarray:
        s = gain_basis(lvl, len(self.coef), self.level_lo, self.level_hi, self.level_unit) @ self.coef
        return static_gain_values(s, self.gain_db)

    def process_block(self, x):
        x = np.asarray(x, np.float64)
        n = len(x)
        if n == 0:
            return x
        lvl = peak_levels(x, self.window, self._whist)
        if self.window:
            self._whist = np.concatenate([self._whist, x])[-self.window:]
        g, _, self._g = smooth_gain(self.static_gain(lvl), self.att, self.rel, self._g)
        if self.lookahead:
            buf = np.concatenate([self._xhist, x])
            xd, self._xhist = buf[:n], buf[n:]
        else:
            xd = x
        return g * xd

    def config(self):
        return {"lookahead": self.lookahead, "window": self.window, "attack_s": self.attack_s,
                "release_s": self.release_s, "level_lo": self.level_lo, "level_hi": self.level_hi,
                "level_coefs": len(self.coef), "adapted_level_knots": self.level_unit is not None,
                "gain_db": self.gain_db}

    def tensors(self):
        out = {"coef": self.coef}
        if self.level_unit is not None:
            out["level_knots"] = self.level_unit
        return out

    @classmethod
    def from_parts(cls, sample_rate, config, tensors):
        coef = tensors["coef"]
        if coef.shape != (config["level_coefs"],):
            raise ValueError("lookahead gain coefficient shape does not match the manifest")
        if not (0 <= config["lookahead"] <= MAX_LOOKAHEAD and 0 <= config["window"] <= MAX_LOOKAHEAD
                and config["attack_s"] >= 0 and config["release_s"] >= 0):
            raise ValueError("lookahead gain settings are out of range")
        return cls(sample_rate, lookahead=config["lookahead"], window=config["window"],
                   attack_s=config["attack_s"], release_s=config["release_s"], level_lo=config["level_lo"],
                   level_hi=config["level_hi"], coef=coef,
                   level_unit=tensors["level_knots"] if config.get("adapted_level_knots") else None,
                   gain_db=bool(config.get("gain_db", False)))
