"""Test signal generators.

Every generator is a pure function of its arguments and seed, so any signal in
a record can be regenerated exactly. Levels are peak levels: 0 dBFS is a sine
with peak 1.0. RMS and crest factor are recorded alongside.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps

FS = 48000


def db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-30))


def from_db(level_db: float) -> float:
    return 10.0 ** (level_db / 20.0)


def level_stats(x: np.ndarray) -> dict:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return {"peak_dbfs": round(db(peak), 4), "rms_dbfs": round(db(rms), 4),
            "crest_db": round(db(peak) - db(rms), 4) if rms > 0 else 0.0}


def coherent_bin(freq: float, n_fft: int, fs: int = FS, odd: bool = True) -> int:
    """FFT bin nearest to freq; odd bins keep harmonic and folded products apart."""
    k = max(1, int(round(freq * n_fft / fs)))
    if odd and k % 2 == 0:
        k += 1 if freq * n_fft / fs >= k else -1
    return max(1, k)


def _fade(x: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    if n_in:
        x[:n_in] *= 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, n_in))
    if n_out:
        x[-n_out:] *= 0.5 + 0.5 * np.cos(np.linspace(0, math.pi, n_out))
    return x


def _norm_peak(x: np.ndarray, peak_dbfs: float) -> np.ndarray:
    m = np.max(np.abs(x))
    return x * (from_db(peak_dbfs) / m) if m > 0 else x


# ---------------------------------------------------------------- deterministic


def silence(seconds: float, fs: int = FS, seed=None) -> np.ndarray:
    return np.zeros(int(round(seconds * fs)))


def sine(freq: float, samples: int, peak_dbfs: float, phase: float = 0.0, fs: int = FS, seed=None) -> np.ndarray:
    n = np.arange(int(samples))
    return from_db(peak_dbfs) * np.sin(2 * math.pi * freq * n / fs + phase)


def exp_sweep(f0: float, f1: float, seconds: float, peak_dbfs: float, fade_s: float = 0.05,
              fs: int = FS, seed=None) -> np.ndarray:
    n = int(round(seconds * fs))
    t = np.arange(n) / fs
    r = math.log(f1 / f0)
    x = np.sin(2 * math.pi * f0 * seconds / r * (np.exp(t * r / seconds) - 1))
    nf = int(fade_s * fs)
    return from_db(peak_dbfs) * _fade(x, nf, nf // 5)


def two_tone(f1: float, f2: float, samples: int, peak_dbfs: float, ratio: float = 1.0,
             fs: int = FS, seed=None) -> np.ndarray:
    """Two sines with amplitude ratio a1:a2 = ratio:1, scaled so the sum peaks at peak_dbfs."""
    n = np.arange(int(samples))
    a1, a2 = ratio / (ratio + 1), 1 / (ratio + 1)
    x = a1 * np.sin(2 * math.pi * f1 * n / fs) + a2 * np.sin(2 * math.pi * f2 * n / fs + 0.3)
    return x * from_db(peak_dbfs)


def level_steps(freq: float, levels_dbfs: list[float], segment_s: float, fs: int = FS, seed=None) -> np.ndarray:
    """A continuous sine whose level jumps between segments at zero crossings of the envelope."""
    seg = int(round(segment_s * fs))
    env = np.concatenate([np.full(seg, from_db(l)) for l in levels_dbfs])
    n = np.arange(len(env))
    return env * np.sin(2 * math.pi * freq * n / fs)


# ---------------------------------------------------------------- seeded


def pink_noise(seconds: float, peak_dbfs: float, seed: int, fs: int = FS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spec[1:] /= np.sqrt(f[1:] / 20.0).clip(1.0, None)
    spec[0] = 0
    return _norm_peak(_fade(np.fft.irfft(spec, n), 480, 480), peak_dbfs)


def noise(seconds: float, rms_dbfs: float, seed: int, kind: str = "gauss", band: tuple | None = None,
          fs: int = FS) -> np.ndarray:
    """Noise with a set RMS level; kind sets the crest factor (uniform, gauss, laplace, sparse)."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    if kind == "uniform":
        x = rng.uniform(-1, 1, n)
    elif kind == "laplace":
        x = rng.laplace(size=n)
    elif kind == "sparse":
        x = rng.standard_normal(n) * (rng.random(n) < 0.05)
    else:
        x = rng.standard_normal(n)
    if band:
        sos = sps.butter(4, band, btype="bandpass", fs=fs, output="sos")
        x = sps.sosfilt(sos, x)
    x = x / np.sqrt(np.mean(x ** 2)) * from_db(rms_dbfs)
    return np.clip(_fade(x, 240, 240), -1.0, 1.0)


def level_walk_noise(seconds: float, low_dbfs: float, high_dbfs: float, seed: int, segment_s: float = 0.25,
                     fs: int = FS) -> np.ndarray:
    """Gaussian noise whose RMS level jumps every segment: covers the level range."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    seg = int(segment_s * fs)
    levels = rng.uniform(low_dbfs, high_dbfs, n // seg + 1)
    env = np.repeat(10 ** (levels / 20), seg)[:n]
    smooth = int(0.002 * fs)
    env = np.convolve(env, np.ones(smooth) / smooth, mode="same")
    x = rng.standard_normal(n) * env
    if rng.random() < 0.5:
        sos = sps.butter(2, rng.uniform(200, 15000), btype="lowpass", fs=fs, output="sos")
        x = sps.sosfilt(sos, x) * 1.5
    return np.clip(x, -1.0, 1.0)


def tone_walk(seconds: float, low_dbfs: float, high_dbfs: float, seed: int, segment_s: float = 0.4,
              fs: int = FS) -> np.ndarray:
    """One to three steady tones at random frequencies (30 Hz to 12 kHz) whose peak level jumps
    every segment: low crest factor, so the RMS level reaches the peak level,
    as the measurement's steady tones do."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    seg = int(segment_s * fs)
    out = np.zeros(n)
    t = np.arange(seg) / fs
    for a in range(0, n, seg):
        # Half the steps are a single tone, and a third sit in the top 3 dB:
        # a resonant stage before a curve only reaches its full range with a
        # loud tone near its resonance, as in the measurement.
        k = 1 if rng.random() < 0.5 else int(rng.integers(2, 4))
        freqs = np.exp(rng.uniform(np.log(30.0), np.log(12000.0), k))
        x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in freqs)
        level = rng.uniform(high_dbfs - 3.0, high_dbfs) if rng.random() < 1 / 3 else rng.uniform(low_dbfs, high_dbfs)
        x *= 10 ** (level / 20) / np.max(np.abs(x))
        out[a:a + seg] = x[: n - a]
    ramp = int(0.002 * fs)
    env = np.convolve(np.abs(out) > 0, np.ones(ramp) / ramp, mode="same")
    return out * np.minimum(env, 1.0)


def transients(seconds: float, peak_dbfs: float, seed: int, rate_hz: float = 4.0, fs: int = FS) -> np.ndarray:
    """Decaying noise and tone bursts at random times and levels."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    x = np.zeros(n)
    t = 0
    while True:
        t += int(rng.exponential(fs / rate_hz)) + 1
        if t >= n:
            break
        length = int(rng.uniform(0.02, 0.4) * fs)
        tau = rng.uniform(0.003, 0.1) * fs
        k = np.arange(min(length, n - t))
        env = np.exp(-k / tau) * rng.uniform(0.05, 1.0)
        if rng.random() < 0.5:
            burst = rng.standard_normal(len(k))
        else:
            burst = np.sin(2 * math.pi * rng.uniform(40, 8000) * k / fs)
        x[t:t + len(k)] += env * burst
    return _norm_peak(x, peak_dbfs)


def synth_music(seconds: float, peak_dbfs: float, seed: int, voice: str = "a", fs: int = FS) -> np.ndarray:
    """Synthetic polyphonic material: harmonic notes with envelopes.

    voice "a" and "b" use different spectra and envelopes, so train and test
    material come from different generators.
    """
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    x = np.zeros(n)
    t = 0
    while t < n:
        dur = int(rng.uniform(0.08, 1.2) * fs)
        notes = rng.integers(1, 4)
        for _ in range(notes):
            midi = rng.integers(28, 96)
            f0 = 440.0 * 2 ** ((midi - 69) / 12)
            k = np.arange(min(dur, n - t))
            if voice == "a":
                env = (1 - np.exp(-k / (0.004 * fs))) * np.exp(-k / (rng.uniform(0.05, 0.6) * fs))
                amps = [1 / h ** rng.uniform(1.0, 2.0) for h in range(1, 16)]
            else:
                env = np.minimum(k / (0.03 * fs), 1.0) * (0.7 + 0.3 * np.cos(2 * math.pi * 5 * k / fs))
                amps = [(1.0 if h % 2 else 0.3) / h for h in range(1, 12)]
            tone = np.zeros(len(k))
            for h, a in enumerate(amps, 1):
                if f0 * h < 0.45 * fs:
                    tone += a * np.sin(2 * math.pi * f0 * h * k / fs + rng.uniform(0, 2 * math.pi))
            x[t:t + len(k)] += env * tone * rng.uniform(0.1, 1.0)
        t += int(dur * rng.uniform(0.3, 1.0))
    if voice == "b":
        sos = sps.butter(2, 6000, btype="lowpass", fs=fs, output="sos")
        x = sps.sosfilt(sos, x)
    return _norm_peak(x, peak_dbfs)


def decaying_notes(seconds: float, peak_dbfs: float, seed: int, fs: int = FS) -> np.ndarray:
    """Struck or plucked notes left to ring: harmonic tones whose upper
    harmonics die away faster than the fundamental, with long decays (0.3 to
    3 s) that carry a level-dependent target slowly down through its whole
    level range. Notes start from silence, over a previous note still
    ringing, or in quick repeats, so the target's recovery is seen after
    short and long histories alike. Mostly low pitches, where a
    compressor's gain ripple and recovery are most exposed."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    x = np.zeros(n)
    t = int(rng.uniform(0.0, 0.3) * fs)
    while t < n:
        f0 = float(np.exp(rng.uniform(np.log(30.0), np.log(1000.0)))) if rng.random() < 0.3 else \
            float(np.exp(rng.uniform(np.log(30.0), np.log(250.0))))
        tau = rng.uniform(0.3, 3.0)
        bright = rng.uniform(1.0, 6.0)          # how much faster the top harmonics fade
        k = np.arange(min(int(5 * tau * fs), n - t))
        attack = 1 - np.exp(-k / (rng.uniform(0.0005, 0.01) * fs))
        tone = np.zeros(len(k))
        for h in range(1, 25):
            if f0 * h >= 0.45 * fs:
                break
            a = h ** -rng.uniform(0.8, 1.8)
            tone += a * np.exp(-k * (1 + bright * (h - 1) / 8) / (tau * fs)) * \
                np.sin(2 * math.pi * f0 * h * k / fs + rng.uniform(0, 2 * math.pi))
        x[t:t + len(k)] += attack * tone * 10 ** (rng.uniform(-12.0, 0.0) / 20)
        mode = rng.random()
        if mode < 0.35:
            gap = tau * rng.uniform(3.0, 5.0)     # rings out to silence first
        elif mode < 0.75:
            gap = tau * rng.uniform(0.5, 2.0)     # struck again while still ringing
        else:
            gap = rng.uniform(0.08, 0.3)          # quick repeats build up history
        t += int(gap * fs)
    return _norm_peak(x, peak_dbfs)


def asym_tone(freq: float, samples: int, peak_dbfs: float, second: float = 0.5, phase: float = 0.0,
              fs: int = FS, seed=None) -> np.ndarray:
    """A sine plus `second` times its second harmonic: positive and negative
    peaks differ, so even-order (asymmetric) behaviour is driven harder at a
    given peak level than by a plain sine."""
    n = np.arange(int(samples))
    w = 2 * math.pi * freq * n / fs
    x = np.sin(w) + second * np.sin(2 * w + phase)
    ramp = min(len(x) // 4, int(0.005 * fs))
    return _norm_peak(_fade(x, ramp, ramp), peak_dbfs)


GENERATORS = {
    "silence": silence, "sine": sine, "exp_sweep": exp_sweep, "two_tone": two_tone, "asym_tone": asym_tone,
    "level_steps": level_steps, "pink_noise": pink_noise, "noise": noise,
    "level_walk_noise": level_walk_noise, "tone_walk": tone_walk, "transients": transients, "synth_music": synth_music,
    "decaying_notes": decaying_notes,
}

SEEDED = {"pink_noise", "noise", "level_walk_noise", "tone_walk", "transients", "synth_music", "decaying_notes"}


@dataclass
class Signal:
    id: str
    generator: str
    args: dict
    seed: int | None = None
    split: str = "measure"
    samples: np.ndarray = field(default=None, repr=False)

    def record(self, input_sha: str, output_sha: str) -> dict:
        rec = {"id": self.id, "generator": self.generator, "args": self.args, "seed": self.seed,
               "input_sha256": input_sha, "output_sha256": output_sha, "split": self.split}
        rec.update(level_stats(self.samples))
        return rec


def generate(sig_id: str, generator: str, args: dict, seed: int | None = None, split: str = "measure",
             fs: int = FS) -> Signal:
    fn = GENERATORS[generator]
    kwargs = dict(args)
    if generator in SEEDED:
        if seed is None:
            raise ValueError(f"{generator} needs a seed")
        kwargs["seed"] = seed
    x = fn(fs=fs, **kwargs).astype(np.float32)
    return Signal(sig_id, generator, dict(args), seed, split, x)
