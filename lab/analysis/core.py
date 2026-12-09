"""Analysis primitives. All inputs are float arrays at the session rate."""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-30


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), EPS))


def null_db(reference: np.ndarray, other: np.ndarray) -> float:
    """Residual of other against reference, in dB relative to the reference RMS."""
    a = np.asarray(reference, np.float64)
    b = np.asarray(other, np.float64)
    n = min(len(a), len(b))
    ref = math.sqrt(np.mean(a[:n] ** 2))
    if ref == 0:
        return 0.0 if np.any(b[:n]) else -math.inf
    res = math.sqrt(np.mean((a[:n] - b[:n]) ** 2))
    return 20 * math.log10(res / ref) if res > 0 else -math.inf


def esr(target: np.ndarray, clone: np.ndarray) -> float:
    y = np.asarray(target, np.float64)
    e = y - np.asarray(clone, np.float64)
    den = np.sum(y ** 2)
    return float(np.sum(e ** 2) / den) if den > 0 else math.inf


def next_pow2(n: int) -> int:
    return 1 << int(math.ceil(math.log2(max(n, 1))))


# ---------------------------------------------------------------- linear


def impulse_response(x: np.ndarray, y: np.ndarray, n_ir: int, pre: int = 0) -> np.ndarray:
    """Causal impulse response by spectral division.

    With an exponential sweep, harmonic responses land at negative time, so
    keeping only the causal part (plus `pre` samples before zero) removes them.
    """
    n = next_pow2(len(x) + len(y))
    xs = np.fft.rfft(np.asarray(x, np.float64), n)
    ys = np.fft.rfft(np.asarray(y, np.float64), n)
    mag2 = np.abs(xs) ** 2
    reg = mag2.max() * 1e-14
    h = np.fft.irfft(ys * np.conj(xs) / (mag2 + reg), n)
    if pre:
        return np.concatenate([h[-pre:], h[:n_ir]])
    return h[:n_ir]


def dtft(h: np.ndarray, freqs: np.ndarray, fs: float, offset: int = 0) -> np.ndarray:
    """Response of FIR h at arbitrary frequencies; h[0] sits at time `-offset`."""
    n = np.arange(len(h)) - offset
    out = np.empty(len(freqs), complex)
    for i, f in enumerate(np.asarray(freqs, float)):
        out[i] = np.dot(h, np.exp(-2j * math.pi * f * n / fs))
    return out


def response(h: np.ndarray, freqs: np.ndarray, fs: float, latency: int = 0) -> np.ndarray:
    """Complex response with a fixed integer latency removed."""
    return dtft(h, freqs, fs, offset=latency)


def group_delay(h_complex: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    phase = np.unwrap(np.angle(h_complex))
    return -np.gradient(phase, 2 * math.pi * np.asarray(freqs, float))


def ir_length(h: np.ndarray, start: int, floor_db: float = -60.0) -> int:
    """Samples from `start` until the remaining tail energy is below floor_db."""
    e = np.asarray(h[start:], np.float64) ** 2
    total = e.sum()
    if total <= 0:
        return 0
    tail = np.cumsum(e[::-1])[::-1] / total
    above = np.nonzero(tail > 10 ** (floor_db / 10))[0]
    return int(above[-1] + 1) if len(above) else 0


def estimate_latency(h: np.ndarray, onset_db: float = -20.0) -> int:
    """Integer latency from an impulse response: the first sample, searching
    back from the peak, where |h| is within onset_db of the peak."""
    a = np.abs(h)
    peak = int(np.argmax(a))
    limit = a[peak] * 10 ** (onset_db / 20)
    i = peak
    while i > 0 and a[i - 1] >= limit:
        i -= 1
    return i


# ---------------------------------------------------------------- spectra


def coherent_spectrum(y: np.ndarray) -> np.ndarray:
    """Peak-amplitude spectrum of a coherently sampled block (no window)."""
    return np.fft.rfft(np.asarray(y, np.float64)) / (len(y) / 2)


def harmonic_bins(k: int, n: int, count: int) -> list[int]:
    return [k * m for m in range(1, count + 1) if k * m < n // 2]


def folded_bin(b: int, n: int) -> int:
    b = b % n
    return n - b if b > n // 2 else b


def analyse_tone(y: np.ndarray, x: np.ndarray, k: int, n_harm: int = 9, n_fold: int = 64) -> dict:
    """Harmonics, DC and folded products of a coherent tone at bin k.

    y is the output block, x the latency-aligned input block. Harmonic phases
    are referenced to the input fundamental, so they are comparable between
    target and clone.
    """
    n = len(y)
    ys = coherent_spectrum(y)
    xs = coherent_spectrum(x)
    ref = xs[k] / abs(xs[k])
    h = np.full(n_harm, np.nan + 0j)
    for m in range(1, n_harm + 1):
        if k * m < n // 2:
            h[m - 1] = ys[k * m] / ref ** m
    harm = set(harmonic_bins(k, n, n // 2))
    folded = set()
    for m in range(2, n_fold + 1):
        b = folded_bin(k * m, n)
        if b and b not in harm and k * m >= n // 2:
            folded.add(b)
    power = np.abs(ys) ** 2
    fold_power = float(sum(power[b] for b in folded)) / 2
    other = power.copy()
    other[0] = 0
    for b in harm | folded:
        other[b] = 0
    fund = abs(h[0])
    return {
        "harmonics": h,                      # complex peak amplitudes H1..Hn
        "dc": float(ys[0].real / 2),
        "fold_db": 10 * math.log10(fold_power + EPS) - db(fund),
        "residual_db": 10 * math.log10(other.sum() / 2 + EPS) - db(fund),
        "gain": h[0] / abs(xs[k]),
        "input_amplitude": float(abs(xs[k])),
    }


def thd_db(harmonics: np.ndarray) -> float:
    h = np.abs(harmonics[~np.isnan(harmonics)])
    if len(h) < 2 or h[0] == 0:
        return -math.inf
    return 10 * math.log10(np.sum(h[1:] ** 2) / h[0] ** 2 + EPS)


def imd_products(y: np.ndarray, k1: int, k2: int, order: int = 5) -> dict:
    """Levels in dBc of products p*f1 + q*f2 with |p|+|q| <= order, excluding the tones."""
    n = len(y)
    s = np.abs(coherent_spectrum(y))
    ref = max(s[k1], s[k2])
    out = {}
    for p in range(-order, order + 1):
        for q in range(-order, order + 1):
            if abs(p) + abs(q) < 2 or abs(p) + abs(q) > order:
                continue
            b = p * k1 + q * k2
            if b <= 0 or b >= n // 2 or b in (k1, k2):
                continue
            out[f"{p},{q}"] = float(db(s[b]) - db(ref))
    return out


# ---------------------------------------------------------------- curves and dynamics


def transfer_curve(x: np.ndarray, y: np.ndarray, points: int = 201) -> dict:
    """Static transfer curve from a latency-aligned slow sine, as rising and
    falling branches binned on a uniform input grid."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    amp = np.max(np.abs(x))
    grid = np.linspace(-amp, amp, points)
    rising = np.gradient(x) >= 0
    out = {}
    for name, mask in (("rising", rising), ("falling", ~rising)):
        idx = np.clip(np.round((x[mask] + amp) / (2 * amp) * (points - 1)).astype(int), 0, points - 1)
        sums = np.bincount(idx, y[mask], points)
        counts = np.bincount(idx, None, points)
        with np.errstate(invalid="ignore"):
            out[name] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    out["input"] = grid
    return out


def envelope_db(y: np.ndarray, window: int) -> np.ndarray:
    """Sliding RMS level in dB, one value per sample (centred window)."""
    p = np.convolve(np.asarray(y, np.float64) ** 2, np.ones(window) / window, mode="same")
    return 10 * np.log10(p + EPS)


def step_timing(gain_db: np.ndarray, step_at: int, fs: float, settle: int) -> dict:
    """Time constant and final change of a gain trajectory after a level step.

    The time constant is the time to complete 63.2 % of the final change in dB.
    """
    before = float(np.median(gain_db[max(0, step_at - settle // 4):step_at - 1]))
    after_seg = gain_db[step_at:step_at + settle]
    final = float(np.median(after_seg[-max(1, settle // 8):]))
    change = final - before
    if abs(change) < 1e-3:
        return {"change_db": change, "tau_s": 0.0}
    progress = (after_seg - before) / change
    reached = np.nonzero(progress >= 1 - math.exp(-1))[0]
    tau = reached[0] / fs if len(reached) else math.inf
    return {"change_db": change, "tau_s": float(tau)}
