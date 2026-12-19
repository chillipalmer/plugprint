"""The fixed measurement sequence run on every capture.

Steps: integrity, latency, repeatability floor, linear profile, nonlinear
profile, intermodulation, memory and dynamics, then rate, block-size,
time-invariance and history checks feeding the behaviour taxonomy. The dataset
render for fitting lives in lab.dataset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import records
from .analysis import core as A
from .render import RenderBackend, RenderUnsupported, render
from .signals import coherent_bin, generate
from .signals.generators import Signal

FS = 48000
THIRD_OCTAVES = [1000.0 * 2 ** (k / 3) for k in range(-17, 14)]   # 19.7 Hz .. 20.2 kHz
LADDER = [-48.0, -42.0, -36.0, -30.0, -24.0, -18.0, -12.0, -6.0, 0.0]


@dataclass(frozen=True)
class MeasureConfig:
    sample_rate: int = FS
    block_size: int = 512
    warmup_s: float = 1.0
    sweep_s: float = 10.0
    sweep_levels: tuple = (-48.0, -30.0, -18.0)
    ir_length: int = 1 << 15
    tone_fft: int = 16384
    freqs: tuple = tuple(THIRD_OCTAVES)
    levels: tuple = tuple(LADDER)
    harmonics: int = 9
    transfer_freq: float = 50.0
    imd_fft: int = 65536
    imd_levels: tuple = (-18.0, -6.0, 0.0)
    dyn_freq: float = 1000.0
    dyn_segment_s: float = 1.0
    history_probe_s: float = 8.0
    repeats: int = 2
    alt_sample_rate: int = 96000
    alt_block_size: int = 64
    check_freqs: tuple = (100.0, 1000.0, 5000.0)
    rate_and_block_checks: bool = True

    @classmethod
    def preset(cls, name: str) -> "MeasureConfig":
        if name == "full":
            return cls()
        if name == "quick":
            return cls(sweep_s=4.0, freqs=tuple(THIRD_OCTAVES[::3]), levels=(-48.0, -30.0, -18.0, -6.0, 0.0),
                       warmup_s=0.5, history_probe_s=2.5, repeats=2, check_freqs=(1000.0,))
        raise ValueError(f"unknown preset {name!r}")


# Samples of the response kept ahead of the alignment point when the target
# delays its output beyond what it reports, so pre-ringing stays causal.
ALIGN_GUARD = 32


def alignment(onset: int, reported: int | None) -> int:
    """The shift that aligns the target's output with its input for analysis
    and fitting. Only reported latency is meant to be compensated, so the
    shift never goes past it by more than ALIGN_GUARD; delay beyond that stays
    part of the effect. A target that reports more than it delays is aligned
    at its onset."""
    rep = int(reported or 0)
    return max(0, min(int(onset), max(rep, int(onset) - ALIGN_GUARD)))


PRE_RING_WINDOW = 128     # samples searched before the alignment for early energy
PRE_RING_ENERGY = 1e-9    # energy (fraction of the whole response) allowed to fall before it


def pre_ring_start(h: np.ndarray, align: int) -> int:
    """Move the alignment earlier when the impulse response carries energy
    before it, as linear-phase and oversampling filters do (pre-ringing). A
    causal model aligned after that energy cannot reproduce it, which sets an
    error floor no model size removes. Only the PRE_RING_WINDOW samples before
    the alignment are searched, far closer than any distortion image a sweep
    puts before the response."""
    h = np.asarray(h, np.float64)
    total = float(np.sum(h ** 2))
    start = max(0, int(align) - PRE_RING_WINDOW)
    if total <= 0.0 or align <= 0:
        return int(align)
    early = np.cumsum(h[start:int(align)] ** 2)
    over = np.flatnonzero(early > PRE_RING_ENERGY * total)
    return int(start + over[0]) if len(over) else int(align)


@dataclass
class Measurement:
    """Everything one measurement run produced, ready for taxonomy and validation.

    `latency` is the onset of the impulse response, used to window every
    analysis; `reported_latency` is what the target declares; `alignment`
    (see the function of that name) is the shift used for the training data
    and the clone.
    """
    target: dict
    config: MeasureConfig
    latency: int
    reported_latency: int | None
    floor_db: float
    integrity: dict
    sweeps: dict = field(default_factory=dict)        # level -> impulse response
    tones: dict = field(default_factory=dict)         # (freq, level) -> analysis
    transfer: dict = field(default_factory=dict)      # level -> curve
    imd: dict = field(default_factory=dict)
    dynamics: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)        # rate, block, time invariance, history
    headroom_ok: bool = False
    experiments: list = field(default_factory=list)
    alignment: int | None = None

    @property
    def align(self) -> int:
        return self.latency if self.alignment is None else int(self.alignment)

    @property
    def effect_delay(self) -> int:
        """Delay the effect adds beyond its reported latency (negative when it
        reports more than it delays)."""
        return int(self.latency) - int(self.reported_latency or 0)


# ---------------------------------------------------------------- stimulus plan


def _tone_len(cfg: MeasureConfig, n_fft: int, latency: int, fs: int) -> int:
    return int(cfg.warmup_s * fs) + n_fft + latency


def tone_signal(freq: float, level: float, cfg: MeasureConfig, latency: int, n_fft: int | None = None,
                fs: int | None = None) -> tuple[Signal, int]:
    fs = fs or cfg.sample_rate
    n_fft = n_fft or cfg.tone_fft
    k = coherent_bin(freq, n_fft, fs)
    f = k * fs / n_fft
    sig = generate(f"tone_{f:.3f}_{level:+.0f}", "sine",
                   {"freq": f, "samples": _tone_len(cfg, n_fft, latency, fs), "peak_dbfs": level}, fs=fs)
    return sig, k


class Runner:
    """Renders signals through fresh instances and keeps experiment records."""

    def __init__(self, backend: RenderBackend, cfg: MeasureConfig, store_audio: bool = False):
        self.backend = backend
        self.cfg = cfg
        self.store_audio = store_audio
        self.log: list[dict] = []
        self.reported_latency = None
        self.integrity = {"non_finite_samples": 0, "truncated": False, "peak": 0.0, "retries": 0}

    def run(self, sig: Signal, *, tail: int = 0, fs: int | None = None, block: int | None = None,
            purpose: str = "measure") -> np.ndarray:
        fs = fs or self.cfg.sample_rate
        res = render(self.backend, sig.samples, sample_rate=fs, block_size=block or self.cfg.block_size, tail=tail)
        self.reported_latency = res.reported_latency
        self.integrity["non_finite_samples"] += res.non_finite
        self.integrity["truncated"] |= res.truncated
        self.integrity["retries"] += int(res.info.get("retries", 0))
        self.integrity["peak"] = max(self.integrity["peak"], float(np.max(np.abs(res.output), initial=0.0)))
        if self.store_audio:
            in_sha = records.put_audio(sig.samples, fs)
            out_sha = records.put_audio(res.output, fs)
        else:
            in_sha = records.audio_sha256(sig.samples)
            out_sha = records.audio_sha256(res.output)
        self.log.append({"purpose": purpose, "fs": fs, "block": block or self.cfg.block_size, "tail": tail,
                         "signal": sig.record(in_sha, out_sha), "input": sig.samples, "output": res.output})
        return res.output.astype(np.float64)

    def experiment_records(self, target: dict, latency: int, align: int | None = None) -> list[dict]:
        groups: dict[tuple, list] = {}
        for entry in self.log:
            groups.setdefault((entry["purpose"], entry["fs"], entry["block"]), []).append(entry["signal"])
        out = []
        for (purpose, fs, block), sigs in groups.items():
            rec = {
                "schema": "plugprint.experiment/1", "id": records.new_id("exp"),
                "created_utc": records.utc_now(), "code_version": records.code_version(),
                "target": target, "purpose": purpose,
                "render": {"sample_rate_hz": fs, "block_size": block, "mode": "offline", "channels_in": 1,
                           "channels_out": 1, "reported_latency_samples": self.reported_latency,
                           "measured_latency_samples": latency, "alignment_samples": align},
                "state": {"initial": "fresh", "reset_procedure": "new_instance",
                          "warmup_seconds": self.cfg.warmup_s,
                          "preconditioning_signal": (f"silence_{settle:g}s" if (settle := getattr(
                              self.backend, "settle_s", 0.0)) else None)},
                "signals": sigs,
                "integrity": {"non_finite_samples": self.integrity["non_finite_samples"],
                              "peak_output_dbfs": round(A.db(self.integrity["peak"]).item(), 3),
                              "truncated": bool(self.integrity["truncated"]), "repeat_null_db": None,
                              "retried_renders": int(self.integrity["retries"])},
            }
            out.append(rec)
        return out


# ---------------------------------------------------------------- steps


class TargetRejected(RuntimeError):
    pass


def integrity_check(runner: Runner) -> dict:
    cfg = runner.cfg
    sil = generate("int_silence", "silence", {"seconds": 2.0})
    pink = generate("int_pink", "pink_noise", {"seconds": 1.0, "peak_dbfs": -18.0}, seed=1)
    y0 = runner.run(sil, purpose="integrity")
    y1 = runner.run(pink, tail=cfg.sample_rate // 2, purpose="integrity")
    result = {"silence_peak_dbfs": float(A.db(np.max(np.abs(y0)))), "noise_rms_dbfs": float(A.db(np.std(y1))),
              **{k: v for k, v in runner.integrity.items() if k != "peak"}}
    if runner.integrity["non_finite_samples"] or runner.integrity["truncated"]:
        raise TargetRejected(f"integrity check failed: {result}")
    if not np.any(y1):
        raise TargetRejected("integrity check failed: output is empty")
    return result


def sweep_signal(level: float, cfg: MeasureConfig, fs: int | None = None) -> Signal:
    fs = fs or cfg.sample_rate
    return generate(f"esweep_{level:+.0f}", "exp_sweep",
                    {"f0": 5.0, "f1": 0.49 * fs, "seconds": cfg.sweep_s, "peak_dbfs": level}, fs=fs)


def measure_sweep(runner: Runner, level: float, fs: int | None = None, block: int | None = None,
                  purpose: str = "linear") -> tuple[np.ndarray, np.ndarray]:
    cfg = runner.cfg
    fs = fs or cfg.sample_rate
    sig = sweep_signal(level, cfg, fs)
    y = runner.run(sig, tail=fs, fs=fs, block=block, purpose=purpose)
    return A.impulse_response(sig.samples, y, cfg.ir_length * fs // cfg.sample_rate), y


def measure_tone(runner: Runner, freq: float, level: float, latency: int, fs: int | None = None,
                 block: int | None = None, purpose: str = "nonlinear") -> tuple[dict, np.ndarray]:
    cfg = runner.cfg
    fs = fs or cfg.sample_rate
    n = cfg.tone_fft * fs // cfg.sample_rate
    sig, k = tone_signal(freq, level, cfg, latency, n, fs)
    y = runner.run(sig, fs=fs, block=block, purpose=purpose)
    w = int(cfg.warmup_s * fs)
    res = A.analyse_tone(y[w + latency:w + latency + n], sig.samples[w:w + n], k, cfg.harmonics)
    res["freq"] = k * fs / n
    return res, y


def measure(backend: RenderBackend, cfg: MeasureConfig | None = None, *, store_audio: bool = False,
            progress=None) -> Measurement:
    cfg = cfg or MeasureConfig()
    say = progress or (lambda msg: None)
    runner = Runner(backend, cfg, store_audio)
    fs = cfg.sample_rate

    say("integrity")
    integrity = integrity_check(runner)

    say("latency")
    h_ref, _ = measure_sweep(runner, -18.0, purpose="latency")
    latency = A.estimate_latency(h_ref)

    m = Measurement(target=backend.target.as_record(), config=cfg, latency=latency,
                    reported_latency=runner.reported_latency, floor_db=-math.inf, integrity=integrity,
                    alignment=alignment(latency, runner.reported_latency))
    m.checks["latency"] = latency_split(h_ref, cfg, latency, runner.reported_latency, m.align)

    say("linear profile")
    for level in cfg.sweep_levels:
        h, y = measure_sweep(runner, level)
        m.sweeps[level] = h

    say("nonlinear profile")
    head = generate("headroom", "noise", {"seconds": 0.5, "rms_dbfs": -3.0, "kind": "uniform"}, seed=7)
    head.samples = (head.samples * 2.0 / max(np.max(np.abs(head.samples)), 1e-9)).astype(np.float32)
    yh = runner.run(head, purpose="headroom")
    m.headroom_ok = bool(np.all(np.isfinite(yh)) and np.max(np.abs(yh)) < 16.0)
    levels = list(cfg.levels) + ([6.0] if m.headroom_ok else [])
    for f in cfg.freqs:
        for level in levels:
            res, y = measure_tone(runner, f, level, latency)
            m.tones[(round(res["freq"], 3), level)] = res

    say("transfer curves")
    for level in levels:
        n = fs // 10
        sig = generate(f"transfer_{level:+.0f}", "sine",
                       {"freq": cfg.transfer_freq, "samples": int(cfg.warmup_s * fs) + n + latency,
                        "peak_dbfs": level})
        y = runner.run(sig, purpose="transfer")
        w = int(cfg.warmup_s * fs)
        m.transfer[level] = {"x": sig.samples[w:w + n].astype(np.float64), "y": y[w + latency:w + latency + n]}

    say("intermodulation")
    for name, (f1, f2, ratio) in {"lowhigh": (60.0, 7000.0, 4.0), "highpair": (19000.0, 20000.0, 1.0)}.items():
        for level in cfg.imd_levels:
            k1, k2 = coherent_bin(f1, cfg.imd_fft), coherent_bin(f2, cfg.imd_fft)
            n = cfg.imd_fft
            sig = generate(f"imd_{name}_{level:+.0f}", "two_tone",
                           {"f1": k1 * fs / n, "f2": k2 * fs / n, "samples": int(cfg.warmup_s * fs) + n + latency,
                            "peak_dbfs": level, "ratio": ratio})
            y = runner.run(sig, purpose="intermodulation")
            w = int(cfg.warmup_s * fs)
            m.imd[(name, level)] = A.imd_products(y[w + latency:w + latency + n], k1, k2)

    say("dynamics")
    for name, seq in {"step12": [-30.0, -18.0, -30.0], "step24": [-30.0, -6.0, -30.0]}.items():
        sig = generate(f"dyn_{name}", "level_steps",
                       {"freq": cfg.dyn_freq, "levels_dbfs": [seq[0]] + seq, "segment_s": cfg.dyn_segment_s})
        y = runner.run(sig, tail=latency, purpose="dynamics")
        win = int(round(fs / cfg.dyn_freq))
        gain = A.envelope_db(y[latency:latency + len(sig.samples)], win) - A.envelope_db(sig.samples, win)
        seg = int(cfg.dyn_segment_s * fs)
        m.dynamics[name] = {
            "gain_db": gain[::max(1, win // 4)].astype(np.float32),
            "up": A.step_timing(gain, 2 * seg, fs, seg - win),
            "down": A.step_timing(gain, 3 * seg, fs, seg - win),
        }

    say("lookahead")
    m.checks["lookahead"] = lookahead_check(runner, m, cfg)
    if m.headroom_ok and not m.checks["lookahead"].get("lead_samples"):
        # A limiter whose ceiling sits at full scale barely acts on a 0 dBFS
        # step; try once more with the step 6 dB over.
        loud = lookahead_check(runner, m, cfg, step_dbfs=6.0)
        if loud.get("lead_samples"):
            m.checks["lookahead"] = {**loud, "step_dbfs": 6.0}

    say("history and time invariance")
    probe = int(cfg.history_probe_s * fs)
    def history(loud_dbfs: float) -> dict:
        quiet = generate("hist_quiet", "level_steps", {"freq": 1000.0, "levels_dbfs": [-200.0, -18.0],
                                                       "segment_s": 1.0})
        loud = generate("hist_loud", "level_steps", {"freq": 1000.0, "levels_dbfs": [loud_dbfs, -18.0],
                                                     "segment_s": 1.0})
        for s in (quiet, loud):
            s.samples = np.concatenate([s.samples, generate("p", "sine", {"freq": 1000.0, "samples": probe - fs,
                                                                          "peak_dbfs": -18.0,
                                                                          "phase": 2 * math.pi * 1000.0 * 2})
                                        .samples]).astype(np.float32)
        yq = runner.run(quiet, tail=latency, purpose="history")
        yl = runner.run(loud, tail=latency, purpose="history")
        return history_check(yq, yl, fs, fs + latency, probe)

    m.checks["history"] = history(0.0)
    if m.checks["lookahead"].get("step_dbfs") and m.checks["history"]["after_guard_db"] <= HISTORY_RETRY_DB:
        # Only a target that showed its lookahead over full scale (a limiter
        # with its ceiling at 0 dBFS) gets the louder history passage: other
        # targets driven past full scale can show a recovery (a saturating
        # stage's bias) that no setting a user plays at would reach.
        over = history(6.0)
        if over["after_guard_db"] > m.checks["history"]["after_guard_db"]:
            m.checks["history"] = {**over, "loud_dbfs": 6.0}

    ti = generate("ti_noise", "pink_noise", {"seconds": 2.0, "peak_dbfs": -12.0}, seed=11)
    off = int(0.37 * fs)
    shifted = Signal("ti_noise_offset", "pink_noise", {"seconds": 2.0, "peak_dbfs": -12.0, "offset_s": 0.37},
                     11, "measure", np.concatenate([np.zeros(off, np.float32), ti.samples]))
    y_a = runner.run(ti, tail=fs // 2, purpose="time_invariance")
    y_b = runner.run(shifted, tail=fs // 2, purpose="time_invariance")
    m.checks["time_invariance_null_db"] = A.null_db(y_a, y_b[off:])

    say("repeatability")
    m.floor_db = repeat_floor(runner)

    if cfg.rate_and_block_checks:
        say("rate and block-size checks")
        try:
            m.checks["rate"] = rate_check(runner, m, cfg)
        except RenderUnsupported as exc:
            # A plugin may refuse the second rate; that is a fact about the
            # plugin, not a failed capture. The rate check is then not run.
            m.checks["rate"] = {"magnitude_diff_db": 0.0, "harmonic_diff_db": 0.0, "latency_samples": None,
                                "unsupported": f"{cfg.alt_sample_rate} Hz refused: {exc}"}
        m.checks["block"] = block_check(runner, m, cfg)

    m.experiments = runner.experiment_records(m.target, latency, m.align)
    for rec in m.experiments:
        rec["integrity"]["repeat_null_db"] = None if math.isinf(m.floor_db) else round(m.floor_db, 2)
    return m


LOOKAHEAD_SEGMENT_S = 0.25
LOOKAHEAD_TAPS = 32
LOOKAHEAD_DEV = 0.06      # about 0.5 dB of the quiet tone's amplitude


HISTORY_RETRY_DB = -40.0    # a history difference below this after the guard is retried 6 dB louder


def lookahead_check(runner: Runner, m: Measurement, cfg: MeasureConfig, step_dbfs: float = 0.0) -> dict:
    """How many samples before a loud step the output already departs from
    the quiet tone (after alignment): gain moving before its cause, as a
    lookahead limiter's does.

    A -30 dBFS tone steps to 0 dBFS. A short FIR fitted to the settled quiet
    part predicts the output had the step not come; the lead is how far
    ahead of the step the output leaves that prediction by more than about
    0.5 dB of the quiet amplitude."""
    fs = cfg.sample_rate
    seg = int(LOOKAHEAD_SEGMENT_S * fs)
    sig = generate("lookahead_step", "level_steps",
                   {"freq": cfg.dyn_freq, "levels_dbfs": [-30.0, -30.0, step_dbfs], "segment_s": LOOKAHEAD_SEGMENT_S})
    align = m.align
    y = runner.run(sig, tail=align, purpose="lookahead")[align:align + len(sig.samples)].astype(np.float64)
    x = sig.samples.astype(np.float64)
    step = 2 * seg
    # The fit window ends well before the step, so a lead of up to `guard`
    # samples is not fitted as part of the tone.
    guard = seg // 2
    a, b = seg, step - guard
    X = np.stack([x[a - k:b - k] for k in range(LOOKAHEAD_TAPS)], axis=1)
    h, *_ = np.linalg.lstsq(X, y[a:b], rcond=None)
    pred = np.convolve(x, h)[:len(x)]
    amp = float(np.sqrt(2.0 * np.mean(y[a:b] ** 2)))
    dev = np.abs(y - pred)
    lim = LOOKAHEAD_DEV * amp
    fit_dev = float(np.max(dev[a:b])) if amp > 0 else 0.0
    if amp <= 0 or fit_dev > lim:
        return {"lead_samples": 0, "quiet_amplitude": amp, "fit_deviation": fit_dev, "reliable": False}
    out = np.flatnonzero(dev[b:step] > lim)
    lead = int(step - (b + out[0])) if len(out) else 0
    return {"lead_samples": lead, "quiet_amplitude": amp, "fit_deviation": fit_dev, "reliable": True}


QUIET_REFERENCE_DB = 40.0     # a render's null is never taken against less than the loudest render minus this


def repeat_floor(runner: Runner) -> float:
    """Re-render every measurement signal from fresh instances; the worst null
    between repeats is the repeatability floor (-inf when bit-identical).

    Each null is relative to the larger of that render's own RMS and the
    loudest measurement render's RMS less QUIET_REFERENCE_DB. A target that
    adds a faint, freshly seeded noise floor (dither, a clock-seeded noise
    source) otherwise reads as wholly random on its renders of silence and
    very quiet tones, where that floor is all there is to compare."""
    cfg = runner.cfg
    loudest = max((_rms(e["output"]) for e in runner.log), default=0.0)
    least = loudest * 10 ** (-QUIET_REFERENCE_DB / 20)
    worst = -math.inf
    for _ in range(cfg.repeats - 1):
        for entry in runner.log:
            if entry["purpose"] == "history":
                # Long probes, and their history is what they measure; the
                # other signals cover repeatability.
                continue
            again = render(runner.backend, entry["input"], sample_rate=entry["fs"], block_size=entry["block"],
                           tail=entry["tail"]).output
            if np.array_equal(again, entry["output"]):
                continue
            n = min(len(again), len(entry["output"]))
            diff = _rms(entry["output"][:n].astype(np.float64) - again[:n])
            ref = max(_rms(entry["output"][:n]), least)
            if ref == 0.0:
                return 0.0
            if diff > 0:
                worst = max(worst, 20 * math.log10(diff / ref))
    return worst


def _rms(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    return math.sqrt(float(np.mean(x ** 2))) if len(x) else 0.0


def history_check(y_quiet: np.ndarray, y_loud: np.ndarray, fs: int, start: int, probe: int) -> dict:
    """Compare the same probe after silence and after a loud passage."""
    a = y_quiet[start:start + probe]
    b = y_loud[start:start + probe]
    ref = math.sqrt(np.mean(a ** 2)) or 1e-30
    guard = slice(int(0.1 * fs), int(0.3 * fs))
    diff_guard = math.sqrt(np.mean((a[guard] - b[guard]) ** 2)) / ref
    frame = int(0.01 * fs)
    frames = len(a) // frame
    d = (a[:frames * frame] - b[:frames * frame]).reshape(frames, frame)
    frame_db = 20 * np.log10(np.sqrt(np.mean(d ** 2, axis=1)) / ref + 1e-30)
    above = np.nonzero(frame_db > -60.0)[0]
    settle = (above[-1] + 1) * frame / fs if len(above) else 0.0
    return {"after_guard_db": float(A.db(diff_guard)), "settle_s": float(settle),
            "probe_s": probe / fs, "frame_db": frame_db.astype(np.float32)}


def latency_split(h: np.ndarray, cfg: MeasureConfig, onset: int, reported: int | None, align: int) -> dict:
    """Host-reported latency, impulse onset, the alignment used, and group
    delay per frequency (samples, from the -18 dBFS sweep), kept apart."""
    grid = np.array(cfg.freqs, float)
    df = 0.5  # Hz; a local slope, so no phase unwrapping across the grid
    ratio = A.response(h, grid + df, cfg.sample_rate, onset) / A.response(h, grid - df, cfg.sample_rate, onset)
    gd = onset - np.angle(ratio) / (2 * math.pi * 2 * df) * cfg.sample_rate
    return {"reported_samples": reported, "onset_samples": int(onset), "alignment_samples": int(align),
            "effect_delay_samples": int(onset) - int(reported or 0),
            "group_delay_samples": {f"{f:g}": round(float(d), 3) for f, d in zip(grid, gd)}}


def rate_check(runner: Runner, m: Measurement, cfg: MeasureConfig) -> dict:
    fs2 = cfg.alt_sample_rate
    h2, _ = measure_sweep(runner, -18.0, fs=fs2, purpose="rate")
    lat2 = A.estimate_latency(h2)
    grid = np.array(cfg.freqs)
    r1 = A.response(m.sweeps[-18.0], grid, cfg.sample_rate, m.latency)
    r2 = A.response(h2, grid, fs2, lat2)
    mag_diff = float(np.max(np.abs(A.db(r1) - A.db(r2))))
    harm_diff = 0.0
    for f in cfg.check_freqs:
        for level in (-18.0, 0.0):
            a, _ = measure_tone(runner, f, level, m.latency)
            b, _ = measure_tone(runner, f, level, lat2, fs=fs2, purpose="rate")
            ha, hb = np.abs(a["harmonics"][:5]), np.abs(b["harmonics"][:5])
            ok = (A.db(ha) - A.db(ha[0]) > -80) & ~np.isnan(ha) & ~np.isnan(hb)
            if ok.any():
                harm_diff = max(harm_diff, float(np.max(np.abs(A.db(ha[ok]) - A.db(hb[ok])))))
    return {"magnitude_diff_db": mag_diff, "harmonic_diff_db": harm_diff, "latency_samples": lat2}


def block_check(runner: Runner, m: Measurement, cfg: MeasureConfig) -> dict:
    nulls = []
    sig = sweep_signal(-18.0, cfg)
    a = runner.run(sig, tail=cfg.sample_rate, purpose="block")
    b = runner.run(sig, tail=cfg.sample_rate, block=cfg.alt_block_size, purpose="block")
    nulls.append(A.null_db(a, b))
    for f in cfg.check_freqs:
        _, a = measure_tone(runner, f, 0.0, m.latency, purpose="block")
        _, b = measure_tone(runner, f, 0.0, m.latency, block=cfg.alt_block_size, purpose="block")
        nulls.append(A.null_db(a, b))
    return {"null_db": float(max(nulls))}


# ---------------------------------------------------------------- persistence


def to_arrays(m: Measurement) -> dict[str, np.ndarray]:
    """Flatten a measurement into named arrays for the blob store (no pickle)."""
    import json as _json
    out: dict[str, np.ndarray] = {}
    for lvl, h in m.sweeps.items():
        out[f"sweep_ir|{lvl}"] = np.asarray(h)
    for (f, lvl), res in m.tones.items():
        key = f"{f}|{lvl}"
        out[f"tone_h|{key}"] = res["harmonics"]
        out[f"tone_s|{key}"] = np.array([res["dc"], res["fold_db"], res["residual_db"], res["input_amplitude"]])
    for lvl, tr in m.transfer.items():
        out[f"transfer_x|{lvl}"] = tr["x"]
        out[f"transfer_y|{lvl}"] = tr["y"]
    for name, d in m.dynamics.items():
        out[f"dyn_gain|{name}"] = d["gain_db"]
    out["history_frames"] = m.checks["history"]["frame_db"]
    meta = {
        "target": m.target, "latency": m.latency, "reported_latency": m.reported_latency, "alignment": m.alignment,
        "floor_db": None if math.isinf(m.floor_db) else m.floor_db, "integrity": m.integrity,
        "headroom_ok": m.headroom_ok, "imd": {f"{k[0]}|{k[1]}": v for k, v in m.imd.items()},
        "dynamics": {k: {"up": v["up"], "down": v["down"]} for k, v in m.dynamics.items()},
        "checks": {k: ({kk: vv for kk, vv in v.items() if kk != "frame_db"} if isinstance(v, dict) else v)
                   for k, v in m.checks.items()},
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in m.config.__dict__.items()},
    }
    out["meta_json"] = np.frombuffer(_json.dumps(meta, default=float).encode(), dtype=np.uint8)
    return out


def from_arrays(arrays: dict[str, np.ndarray]) -> Measurement:
    import json as _json
    meta = _json.loads(bytes(arrays["meta_json"]).decode())
    cfg = MeasureConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["config"].items()})
    m = Measurement(target=meta["target"], config=cfg, latency=meta["latency"],
                    reported_latency=meta["reported_latency"],
                    floor_db=-math.inf if meta["floor_db"] is None else meta["floor_db"],
                    integrity=meta["integrity"], headroom_ok=meta["headroom_ok"], alignment=meta.get("alignment"))
    for key, arr in arrays.items():
        kind, _, rest = key.partition("|")
        if kind == "sweep_ir":
            m.sweeps[float(rest)] = arr
        elif kind == "tone_h":
            f, lvl = map(float, rest.split("|"))
            s = arrays[f"tone_s|{rest}"]
            m.tones[(f, lvl)] = {"harmonics": arr, "dc": float(s[0]), "fold_db": float(s[1]),
                                 "residual_db": float(s[2]), "input_amplitude": float(s[3]), "freq": f,
                                 "gain": arr[0] / s[3]}
        elif kind == "transfer_x":
            m.transfer[float(rest)] = {"x": arr, "y": arrays[f"transfer_y|{rest}"]}
    m.imd = {tuple([k.split("|")[0], float(k.split("|")[1])]): v for k, v in meta["imd"].items()}
    for name, d in meta["dynamics"].items():
        m.dynamics[name] = {**d, "gain_db": arrays[f"dyn_gain|{name}"]}
    m.checks = meta["checks"]
    m.checks["history"]["frame_db"] = arrays["history_frames"]
    return m
