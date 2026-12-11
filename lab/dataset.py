"""Paired train, dev and test material, and the guarded loader the fit stage uses.

Test material comes from different generators and seeds than train and dev,
and the fit stage cannot open it: DatasetView refuses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import records
from .render import RenderBackend, render
from .signals import generate
from .signals.generators import Signal

SPLIT_SEED_BASE = {"train": 1_000, "dev": 11_000, "test": 21_000}

TRAIN_FAMILIES = ["noise_gauss", "level_walk", "music_a", "noise_uniform", "transients", "sweep", "noise_laplace", "tone_walk"]
TEST_FAMILIES = ["music_b", "noise_band", "transients_fast", "level_walk_fine"]


@dataclass(frozen=True)
class DatasetConfig:
    train_s: float = 600.0
    dev_s: float = 120.0
    test_s: float = 120.0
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

    @classmethod
    def preset(cls, name: str) -> "DatasetConfig":
        if name == "full":
            return cls()
        if name == "quick":
            return cls(train_s=60.0, dev_s=20.0, test_s=20.0, segment_s=5.0)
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
    if family == "sweep":
        return generate(sid, "exp_sweep", {"f0": 10.0, "f1": 23000.0, "seconds": seconds,
                                           "peak_dbfs": float(rng.uniform(-40, 0))}, None, split)
    raise ValueError(family)


def plan(split: str, cfg: DatasetConfig) -> list[Signal]:
    families = TEST_FAMILIES if split == "test" else TRAIN_FAMILIES
    if split != "test" and cfg.exclude_families:
        unknown = set(cfg.exclude_families) - set(TRAIN_FAMILIES)
        if unknown:
            raise ValueError(f"unknown training families {sorted(unknown)}")
        families = [f for f in families if f not in cfg.exclude_families]
    total = {"train": cfg.train_s, "dev": cfg.dev_s, "test": cfg.test_s}[split]
    count = max(1, int(round(total / cfg.segment_s)))
    out = []
    for i in range(count):
        fam = families[i % len(families)]
        top = cfg.max_peak_dbfs if i % (2 * len(families)) >= len(families) else 0.0
        out.append(_segment(fam, cfg.segment_s, SPLIT_SEED_BASE[split] + i, split, i, top))
    return out


def render_dataset(backend: RenderBackend, cfg: DatasetConfig, latency: int, progress=None) -> dict:
    """Render every split. Each segment is preceded by warm-up material from a
    fresh instance; the stored pair includes the warm-up so stateful models can
    replay it, and `warmup` says how many samples to skip when scoring."""
    say = progress or (lambda msg: None)
    fs = cfg.sample_rate
    nw = int(cfg.warmup_s * fs)
    out: dict = {"splits": {}, "experiments": []}
    for split in ("train", "dev", "test"):
        items = []
        sigs = []
        for sig in plan(split, cfg):
            say(f"dataset {split} {sig.id}")
            warm = generate(f"{sig.id}_warm", "pink_noise", {"seconds": cfg.warmup_s, "peak_dbfs": -18.0},
                            seed=SPLIT_SEED_BASE[split] + 500, split=split).samples
            x = np.concatenate([warm, sig.samples]).astype(np.float32)
            y = render(backend, x, sample_rate=fs, block_size=cfg.block_size, tail=latency).output
            y = y[latency:]  # latency-compensated: y[n] answers x[n]
            in_sha = records.put_audio(x, fs)
            out_sha = records.put_audio(y, fs)
            items.append({"signal_id": sig.id, "input": f"blobs/{in_sha[:2]}/{in_sha}.wav",
                          "output": f"blobs/{out_sha[:2]}/{out_sha}.wav", "seconds": len(x) / fs, "warmup": nw})
            sigs.append(sig.record(in_sha, out_sha))
        out["splits"][split] = items
        out["experiments"].append({"split": split, "signals": sigs})
    return out


class SplitLocked(PermissionError):
    pass


class DatasetView:
    """Loads dataset pairs. A view opened for fitting cannot read the test split."""

    def __init__(self, splits: dict, purpose: str):
        if purpose not in ("fit", "validate"):
            raise ValueError("purpose must be 'fit' or 'validate'")
        self._splits = splits
        self.purpose = purpose

    def probe_indices(self, split: str) -> list[int]:
        """Positions of the adaptive probes in a split (lab.adaptive)."""
        return [i for i, item in enumerate(self._splits.get(split, [])) if item["signal_id"].startswith("probe")]

    def pairs(self, split: str) -> list[tuple[np.ndarray, np.ndarray, int]]:
        if split == "test" and self.purpose != "validate":
            raise SplitLocked("the fit stage cannot open the test split")
        out = []
        for item in self._splits[split]:
            x, _ = records.get_audio(item["input"].rsplit("/", 1)[1][:-4])
            y, _ = records.get_audio(item["output"].rsplit("/", 1)[1][:-4])
            out.append((x.astype(np.float64), y.astype(np.float64), int(item.get("warmup", 0))))
        return out
