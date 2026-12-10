"""Analytic ground truth for tests. Never imported by the lab."""
from __future__ import annotations

import numpy as np
from scipy import signal

from .api import _registry
from .processors import core, dsp


def info(ref: str) -> dict:
    return dict(_registry()[ref]["truth"])


def _sections(ref: str, fs: float) -> list[tuple[np.ndarray, np.ndarray]] | None:
    return {
        "B01": [(np.array([-0.5]), np.array([1.0]))],
        "B02": [(np.r_[np.zeros(37), 1.0], np.array([1.0]))],
        "B03": [dsp.one_pole_lowpass(2000.0, fs)],
        "B04": [dsp.peaking(1000.0, 9.0, 2.0, fs)],
        "B05": core.b05_sections(fs),
        "B13": core.b13_sections(fs),
    }.get(ref)


def frequency_response(ref: str, freqs: np.ndarray, fs: float = 48000.0) -> np.ndarray:
    """Complex response of a linear benchmark, including its latency."""
    sections = _sections(ref, fs)
    if sections is None:
        raise ValueError(f"{ref} has no linear response")
    h = np.ones(len(freqs), complex)
    for b, a in sections:
        h *= signal.freqz(b, a, worN=np.asarray(freqs, float), fs=fs)[1]
    return h


STATIC_CURVES = {"B06": core.soft_clip, "B08": core.hard_clip, "B07": core.asym_clip}


def harmonics(ref: str, amplitude: float, f0: float, fs: float = 48000.0, n: int = 9) -> np.ndarray:
    """Complex harmonic amplitudes H1..Hn of a static benchmark driven by
    amplitude * sin(2 pi f0 t), as peak amplitudes. Phases are referenced to
    the input fundamental: harmonic m is divided by the input phase to the
    power m, the convention the lab's tone analysis uses.

    B07's DC blocker is applied analytically at each harmonic frequency.
    """
    curve = STATIC_CURVES[ref]
    m = 1 << 16
    theta = 2 * np.pi * np.arange(m) / m
    spec = np.fft.rfft(curve(amplitude * np.sin(theta))) / (m / 2)
    out = np.array([spec[k] / (-1j) ** k for k in range(1, n + 1)])
    if ref == "B07":
        b, a = dsp.one_pole_highpass(10.0, fs)
        out *= signal.freqz(b, a, worN=f0 * np.arange(1, n + 1), fs=fs)[1]
    return out
