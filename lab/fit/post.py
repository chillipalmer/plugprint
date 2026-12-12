"""A fixed output filter for level-dependent models.

Many compressors colour the sound even when they are not compressing: a
gentle roll-off and phase shift at the band edges from their input and
output stages. The level-dependent family has no filter stage, so that
colouring otherwise ends up as error everywhere. The filter is read from
the quietest measurement sweep, where the target is linear, and the model
fits the target with the filter divided out; playback applies it after the
model.
"""
from __future__ import annotations

import numpy as np

#: taps kept from the quiet response (long enough for a few-Hz high-pass)
TAPS = 4096
#: the response must differ from a scaled impulse by more than this
#: (energy ratio) for the filter to be used
MIN_COLOUR = 1e-5
#: Tikhonov regularisation of the inverse, relative to the peak power
EPS = 1e-6


def fixed_filter(measurement, taps: int = TAPS) -> np.ndarray | None:
    """The quiet response from the alignment point, faded out over its last
    quarter; None when the target's quiet response is a plain gain or rings
    before the alignment point."""
    if not measurement.sweeps:
        return None
    h = np.asarray(measurement.sweeps[min(measurement.sweeps)], np.float64)
    a = int(measurement.align)
    if a >= len(h):
        return None
    pre = h[max(0, a - taps):a]
    if float(np.sum(pre ** 2)) > MIN_COLOUR * float(h[a]) ** 2:
        # Energy before the alignment point (a linear-phase filter, such as
        # the target's own oversampler): a causal output filter cannot copy
        # it, and the model's oversampler already stands in for it.
        return None
    post = h[a:a + taps].copy()
    if len(post) < taps:
        post = np.pad(post, (0, taps - len(post)))
    fade = taps // 4
    post[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
    peak = post[0] if abs(post[0]) > 0 else 1.0
    rest = post.copy()
    rest[0] -= peak
    if float(np.sum(rest ** 2)) <= MIN_COLOUR * peak ** 2:
        return None
    return post


def deconvolve(y: np.ndarray, post: np.ndarray, eps: float = EPS) -> np.ndarray:
    """y with the filter divided out (regularised where it has little gain)."""
    n = 1 << int(np.ceil(np.log2(len(y) + 2 * len(post))))
    H = np.fft.rfft(post, n)
    Y = np.fft.rfft(y, n)
    p = np.abs(H) ** 2
    return np.fft.irfft(Y * np.conj(H) / (p + eps * p.max()), n)[:len(y)]


def deconvolve_pairs(pairs, post):
    from .data import Pairs
    return Pairs([(x, deconvolve(y, post), w) for x, y, w in pairs], probes=getattr(pairs, "probes", []))
