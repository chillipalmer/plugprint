"""A fixed output filter for level-dependent models.

Many compressors colour the sound even when they are not compressing: a
gentle roll-off and phase shift at the band edges from their input and
output stages. The level-dependent family has no filter stage, so that
colouring otherwise ends up as error everywhere. The filter is read from
the quietest measurement sweep, where the target is linear, and split in
two: the bass part goes before the model (input coupling, which the
detector hears) and the rest after it (the output stage). The model fits
the filtered input to the target with the output part divided out.
"""
from __future__ import annotations

import numpy as np

#: taps kept from the quiet response (long enough for a few-Hz high-pass
#: to settle: 4096 left 0.7% error at 20 Hz for an 8 Hz high-pass)
TAPS = 16384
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


#: colour below this goes before the compressor (input coupling), above it after (output stage)
SPLIT_HZ = 1000.0


def _fir(H, taps):
    h = np.fft.irfft(H)[:taps].copy()
    fade = taps // 16
    h[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
    return h


def _min_phase(logmag: np.ndarray) -> np.ndarray:
    """The minimum-phase spectrum with this log magnitude (folded cepstrum)."""
    c = np.fft.irfft(logmag)
    n = len(c)
    fold = np.zeros(n)
    fold[0] = c[0]
    fold[1:n // 2] = 2.0 * c[1:n // 2]
    fold[n // 2] = c[n // 2]
    return np.exp(np.fft.rfft(fold))


def split(post: np.ndarray, fs: int, split_hz: float = SPLIT_HZ) -> tuple[np.ndarray, np.ndarray]:
    """Split a colouring filter into a bass part (placed before the model,
    where an input coupling stage sits) and the rest (after it, where an
    output stage sits). The treble part is minimum phase with the filter's
    log magnitude faded out below the crossover; the bass part is the
    filter divided by it, so it keeps the filter's own phase and any zero
    at DC, and the parts multiply back to the filter."""
    n = 1 << 17
    H = np.fft.rfft(post, n)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    w = 1.0 / (1.0 + (f / split_hz) ** 4)
    # Broadband gain (make-up gain) belongs to the output part: fade the
    # colour relative to the level at the crossover, or the input part
    # would carry the gain below the crossover as a false bass shelf.
    g = float(np.abs(H[np.argmin(np.abs(f - split_hz))]))
    mag = np.maximum(np.abs(H), 1e-4 * np.abs(H).max()) / g
    hi = g * _min_phase((1.0 - w) * np.log(mag))
    return _fir(H / hi, len(post)), _fir(hi, len(post))


def deconvolve(y: np.ndarray, post: np.ndarray, eps: float = EPS) -> np.ndarray:
    """y with the filter divided out (regularised where it has little gain)."""
    n = 1 << int(np.ceil(np.log2(len(y) + 2 * len(post))))
    H = np.fft.rfft(post, n)
    Y = np.fft.rfft(y, n)
    p = np.abs(H) ** 2
    return np.fft.irfft(Y * np.conj(H) / (p + eps * p.max()), n)[:len(y)]


def prepare_pairs(pairs, pre, post):
    """Training pairs as the level-dependent core sees them: the input
    through the bass part, the target with the output part divided out."""
    from scipy.signal import oaconvolve
    from .data import Pairs
    return Pairs([(oaconvolve(x, pre)[:len(x)], deconvolve(y, post), w) for x, y, w in pairs],
                 probes=getattr(pairs, "probes", []))
