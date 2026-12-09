"""Least-squares FIR fit for linear targets (Wiener-Hopf, Toeplitz solve)."""
from __future__ import annotations

import numpy as np
from scipy import linalg, signal

from ..models import FIRModel


def correlations(pairs, taps: int):
    """Autocorrelation of x and cross-correlation of y with x over lags 0..taps-1,
    summed over every scored region."""
    rxx = np.zeros(taps)
    rxy = np.zeros(taps)
    for x, y, first in pairs:
        xs = x
        ys = np.where(np.arange(len(y)) >= first, y, 0.0)
        full_xx = signal.oaconvolve(xs[first:], xs[first:][::-1])
        mid = len(xs[first:]) - 1
        rxx += full_xx[mid:mid + taps]
        full_xy = signal.oaconvolve(ys, xs[::-1])
        mid = len(xs) - 1
        rxy += full_xy[mid:mid + taps]
    return rxx, rxy


def fit_fir(pairs, taps: int, sample_rate: int, ridge: float = 1e-12, polish: int = 40) -> FIRModel:
    """Toeplitz (autocorrelation) solution, then polished by conjugate gradients
    on the exact least-squares problem over the scored samples, which removes
    the segment-edge bias of the autocorrelation method."""
    from .wh import _masked_fir_ls

    rxx, rxy = correlations(pairs, taps)
    col = rxx.copy()
    col[0] *= 1.0 + ridge
    h = linalg.solve_toeplitz(col, rxy)
    if polish:
        data = []
        for x, y, first in pairs:
            mask = np.zeros(len(x))
            mask[first:] = 1.0
            data.append((x, y, mask))
        h = _masked_fir_ls([[x] for x, _, _ in data], data, [h], iterations=polish)[0]
    return FIRModel(sample_rate, h)


def taps_for(memory_seconds: float, sample_rate: int, minimum: int = 512, maximum: int = 1 << 15) -> int:
    want = int(2 * memory_seconds * sample_rate) + 256
    n = minimum
    while n < want and n < maximum:
        n *= 2
    return n
