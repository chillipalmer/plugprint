"""Paired train, dev, diagnostic and test material, and the guarded loader.

Four splits, each with one job:

    train   fits weights and coefficients
    dev     picks model families, rounds and settings
    diag    steers adaptive experiments and picks between adaptive rounds
    test    the sealed final exam, opened only by lab.validate for a model
            that is already saved and frozen

Test and diagnostic material come from different generators than train and
dev, and from different seeds than each other. A test split can be rendered
again with new seeds (a new generation) when development resumes after an
exam. DatasetView refuses any split its purpose does not allow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import records
from .render import RenderBackend, render
from .signals import generate
from .signals.generators import Signal

SPLIT_SEED_BASE = {"train": 1_000, "dev": 11_000, "test": 21_000, "diag": 31_000}
#: seed offset per test generation; generation 0 is the original test split
TEST_GENERATION_STEP = 100_000

TRAIN_FAMILIES = ["noise_gauss", "level_walk", "music_a", "noise_uniform", "transients", "sweep", "noise_laplace", "tone_walk"]
TEST_FAMILIES = ["music_b", "noise_band", "transients_fast", "level_walk_fine"]
#: optional training families, added to train and dev on request (never to
#: the held-out splits): material a default capture has too little of
EXTRA_FAMILIES = ["decays"]
#: the diagnostic split uses the held-out generators with its own seeds
DIAG_FAMILIES = TEST_FAMILIES
HELD_OUT_SPLITS = ("diag", "test")


@dataclass(frozen=True)
class DatasetConfig:
    train_s: float = 600.0
    dev_s: float = 120.0
    test_s: float = 120.0
    diag_s: float = 60.0
    segment_s: float = 10.0
    warmup_s: float = 1.0
    sample_rate: int = 48000
    block_size: int = 512
    #: largest peak level in the material; raised to +6 dBFS when the target
    #: passes the headroom check, so the fit sees the whole tested range
    max_peak_dbfs: float = 0.0
    #: training families to leave out of train and dev (ablations); the test
    #: split has its own families and never changes
    exclude_families: tuple[str, ...] = ()
    #: optional families (EXTRA_FAMILIES) added to train and dev
    extra_families: tuple[str, ...] = ()
    #: test split seed generation (0 is the original; see plan)
    test_generation: int = 0

    @classmethod
    def preset(cls, name: str) -> "DatasetConfig":
        if name == "full":
            return cls()
        if name == "quick":
            return cls(train_s=60.0, dev_s=20.0, test_s=20.0, diag_s=10.0, segment_s=5.0)
        raise ValueError(f"unknown preset {name!r}")


def _segment(family: str, seconds: float, seed: int, split: str, idx: int, top: float = 0.0) -> Signal:
    rng = np.random.default_rng(seed)
    sig = _segment_base(family, seconds, seed, split, idx, rng)
    if top > 0:
        # Every family, not only the level walks, gets loud segments: a
        # stateful target's detector responds to sustained level, and the
        # measurement's steady tones reach this peak.
        gain = 10 ** (top / 20)
        sig.args["gain"] = gain
        sig.samples = (sig.samples * gain).astype(np.float32)
    return sig


def _segment_base(family, seconds, seed, split, idx, rng) -> Signal:
    sid = f"{split}_{idx:03d}_{family}"
    if family.startswith("noise_") and family != "noise_band":
        kind = family.split("_")[1]
        return generate(sid, "noise", {"seconds": seconds, "rms_dbfs": float(rng.uniform(-40, -10)),
                                       "kind": kind}, seed, split)
    if family == "noise_band":
        lo = float(rng.uniform(60, 400))
        return generate(sid, "noise", {"seconds": seconds, "rms_dbfs": float(rng.uniform(-36, -12)),
                                       "kind": "sparse", "band": [lo, float(rng.uniform(4000, 16000))]}, seed, split)
    if family == "level_walk":
        return generate(sid, "level_walk_noise", {"seconds": seconds, "low_dbfs": -50.0, "high_dbfs": -6.0},
                        seed, split)
    if family == "level_walk_fine":
        return generate(sid, "level_walk_noise", {"seconds": seconds, "low_dbfs": -45.0, "high_dbfs": -3.0,
                                                  "segment_s": 0.1}, seed, split)
    if family == "tone_walk":
        return generate(sid, "tone_walk", {"seconds": seconds, "low_dbfs": -40.0, "high_dbfs": 0.0},
                        seed, split)
    if family == "music_a":
        return generate(sid, "synth_music", {"seconds": seconds, "peak_dbfs": float(rng.uniform(-18, 0)),
                                             "voice": "a"}, seed, split)
    if family == "music_b":
        return generate(sid, "synth_music", {"seconds": seconds, "peak_dbfs": float(rng.uniform(-18, 0)),
                                             "voice": "b"}, seed, split)
    if family == "transients":
        return generate(sid, "transients", {"seconds": seconds, "peak_dbfs": float(rng.uniform(-12, 0))},
                        seed, split)
    if family == "transients_fast":
        return generate(sid, "transients", {"seconds": seconds, "peak_dbfs": float(rng.uniform(-12, 0)),
                                            "rate_hz": 9.0}, seed, split)
    if family == "decays":
        return generate(sid, "decaying_notes", {"seconds": seconds, "peak_dbfs": float(rng.uniform(-12, 0))},
                        seed, split)
    if family == "sweep":
        return generate(sid, "exp_sweep", {"f0": 10.0, "f1": 23000.0, "seconds": seconds,
                                           "peak_dbfs": float(rng.uniform(-40, 0))}, None, split)
    raise ValueError(family)


def plan(split: str, cfg: DatasetConfig, generation: int = 0) -> list[Signal]:
    """The signals of one split. `generation` renews the test split's seeds."""
    if generation and split != "test":
        raise ValueError("only the test split has generations")
    families = TEST_FAMILIES if split in HELD_OUT_SPLITS else TRAIN_FAMILIES
    if split not in HELD_OUT_SPLITS and cfg.exclude_families:
        unknown = set(cfg.exclude_families) - set(TRAIN_FAMILIES)
        if unknown:
            raise ValueError(f"unknown training families {sorted(unknown)}")
        families = [f for f in families if f not in cfg.exclude_families]
    if split not in HELD_OUT_SPLITS and cfg.extra_families:
        unknown = set(cfg.extra_families) - set(EXTRA_FAMILIES)
        if unknown:
            raise ValueError(f"unknown optional families {sorted(unknown)}")
        families = families + [f for f in cfg.extra_families if f not in families]
    total = {"train": cfg.train_s, "dev": cfg.dev_s, "test": cfg.test_s, "diag": cfg.diag_s}[split]
    count = max(1, int(round(total / cfg.segment_s)))
    base = SPLIT_SEED_BASE[split] + TEST_GENERATION_STEP * generation
    out = []
    for i in range(count):
        fam = families[i % len(families)]
        top = cfg.max_peak_dbfs if i % (2 * len(families)) >= len(families) else 0.0
        out.append(_segment(fam, cfg.segment_s, base + i, split, i, top))
    return out


class Integrity:
    """What the renders of one experiment actually did: non-finite samples,
    truncation, retried renders and the output peak, plus a repeat null
    when some renders were made twice."""

    def __init__(self):
        self.non_finite = 0
        self.truncated = False
        self.retries = 0
        self.peak = 0.0
        self.repeat_null_db: float | None = None
        self.dropped: list[str] = []

    def add(self, res) -> None:
        self.non_finite += int(res.non_finite)
        self.truncated |= bool(res.truncated)
        self.retries += int(res.info.get("retries", 0))
        out = np.asarray(res.output)
        finite = out[np.isfinite(out)]
        if len(finite):
            self.peak = max(self.peak, float(np.max(np.abs(finite))))

    def repeat(self, a: np.ndarray, b: np.ndarray) -> None:
        from .analysis.core import null_db
        v = null_db(a, b)
        v = -400.0 if not np.isfinite(v) else round(float(v), 3)
        self.repeat_null_db = v if self.repeat_null_db is None else max(self.repeat_null_db, v)

    def record(self, floor_db: float | None) -> dict:
        """The experiment record's integrity block. Without a repeat render
        here, the capture's repeatability floor stands in, and says so."""
        measured = self.repeat_null_db is not None
        null = self.repeat_null_db if measured else floor_db
        if null is not None and not np.isfinite(null):
            null = -400.0
        out = {"non_finite_samples": self.non_finite, "truncated": self.truncated,
               "retried_renders": self.retries,
               "peak_output_dbfs": round(20 * float(np.log10(self.peak)), 3) if self.peak > 0 else None,
               "repeat_null_db": null, "repeat_null_source": "measured" if measured else "capture_floor"}
        if self.dropped:
            out["dropped_signals"] = list(self.dropped)
        return out


class RenderIntegrityError(RuntimeError):
    pass


def render_split(backend: RenderBackend, cfg: DatasetConfig, latency: int, split: str, generation: int = 0,
                 progress=None, integrity: Integrity | None = None) -> tuple[list[dict], list[dict]]:
    """Render one split: (items for the capture, signal records). A render
    with non-finite samples or truncated output stops the capture: a split
    with holes in it would be scored as if complete."""
    say = progress or (lambda msg: None)
    fs = cfg.sample_rate
    nw = int(cfg.warmup_s * fs)
    items, sigs = [], []
    integ = integrity if integrity is not None else Integrity()
    for sig in plan(split, cfg, generation):
        say(f"dataset {split} {sig.id}")
        warm = generate(f"{sig.id}_warm", "pink_noise", {"seconds": cfg.warmup_s, "peak_dbfs": -18.0},
                        seed=SPLIT_SEED_BASE[split] + 500, split=split).samples
        x = np.concatenate([warm, sig.samples]).astype(np.float32)
        res = render(backend, x, sample_rate=fs, block_size=cfg.block_size, tail=latency)
        integ.add(res)
        if not res.ok:
            raise RenderIntegrityError(f"{split} signal {sig.id}: {res.non_finite} non-finite samples, "
                                       f"truncated {res.truncated}")
        y = res.output[latency:]  # latency-compensated: y[n] answers x[n]
        in_sha = records.put_audio(x, fs)
        out_sha = records.put_audio(y, fs)
        items.append({"signal_id": sig.id, "input": f"blobs/{in_sha[:2]}/{in_sha}.wav",
                      "output": f"blobs/{out_sha[:2]}/{out_sha}.wav", "seconds": len(x) / fs, "warmup": nw})
        sigs.append(sig.record(in_sha, out_sha))
    return items, sigs


def render_dataset(backend: RenderBackend, cfg: DatasetConfig, latency: int, progress=None) -> dict:
    """Render every split. Each segment is preceded by warm-up material from a
    fresh instance; the stored pair includes the warm-up so stateful models can
    replay it, and `warmup` says how many samples to skip when scoring."""
    out: dict = {"splits": {}, "experiments": []}
    for split in ("train", "dev", "diag", "test"):
        integ = Integrity()
        gen = cfg.test_generation if split == "test" else 0
        items, sigs = render_split(backend, cfg, latency, split, generation=gen, progress=progress,
                                   integrity=integ)
        out["splits"][split] = items
        out["experiments"].append({"split": split, "signals": sigs, "integrity": integ})
    return out


def exam_fingerprint(splits: dict) -> str:
    """Identifies a test split by its rendered audio, so two exams can tell
    whether they used the same test material."""
    import hashlib
    h = hashlib.sha256()
    for item in splits.get("test", []):
        h.update(item["input"].encode())
        h.update(item["output"].encode())
    return h.hexdigest()[:16]


class SplitLocked(PermissionError):
    pass


#: which splits each purpose may open
ALLOWED = {
    "fit": ("train", "dev"),                 # fitting and model choice
    "diagnose": ("train", "dev", "diag"),    # adaptive experiments
    "exam": ("train", "dev", "diag", "test"),  # the final exam (lab.validate)
}


class DatasetView:
    """Loads dataset pairs, refusing any split the purpose does not allow:
    only an exam can open the test split, and fitting cannot open the
    diagnostic split either."""

    def __init__(self, splits: dict, purpose: str):
        if purpose not in ALLOWED:
            raise ValueError(f"purpose must be one of {', '.join(ALLOWED)}")
        self._splits = splits
        self.purpose = purpose

    def probe_indices(self, split: str) -> list[int]:
        """Positions of the adaptive probes in a split (lab.adaptive)."""
        return [i for i, item in enumerate(self._splits.get(split, [])) if item["signal_id"].startswith("probe")]

    def pairs(self, split: str) -> list[tuple[np.ndarray, np.ndarray, int]]:
        if split not in ALLOWED[self.purpose]:
            raise SplitLocked(f"a {self.purpose} view cannot open the {split} split")
        out = []
        for item in self._splits[split]:
            x, _ = records.get_audio(item["input"].rsplit("/", 1)[1][:-4])
            y, _ = records.get_audio(item["output"].rsplit("/", 1)[1][:-4])
            out.append((x.astype(np.float64), y.astype(np.float64), int(item.get("warmup", 0))))
        return out
