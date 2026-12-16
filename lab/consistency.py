"""Render consistency: does the target sound the same in real-time process
mode and at other block sizes as in the offline renders the lab fits to?

A short fixed signal (a sweep, noise bursts at three levels and a tone that
steps up and down) is rendered from fresh instances: offline at the
capture's block size (the reference) and again the same way (the repeat),
offline at small and large blocks, and in real-time mode at the capture's
block size. Each variant is nulled against the reference. A null worse than
the limit (the larger of -100 dB and 6 dB above the repeat null) means the
target behaves differently there; the clone is still fitted to offline
renders, so the report says where the clone may not match.

These rows describe the target. They do not change a clone's verdict.
"""
from __future__ import annotations

import math
from dataclasses import replace, is_dataclass

import numpy as np

from .analysis.core import null_db
from .render import render
from .render.base import RenderUnsupported

SMALL_BLOCK, LARGE_BLOCK = 64, 4096
ABS_LIMIT_DB = -100.0
FLOOR_MARGIN_DB = 6.0
TAIL_S = 0.5


def signal(fs: int, seed: int = 4242) -> np.ndarray:
    """About 6 s: log sweep at -12 dBFS, noise bursts at -30, -18 and -6 dBFS,
    and a 220 Hz tone stepping -24 -> -6 -> -24 dBFS."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(2.0 * fs)) / fs
    f0, f1, T = 20.0, 20000.0, 2.0
    k = math.log(f1 / f0)
    sweep = 10 ** (-12 / 20) * np.sin(2 * np.pi * f0 * T / k * (np.exp(t / T * k) - 1))
    bursts = []
    for level in (-30.0, -18.0, -6.0):
        n = rng.standard_normal(int(0.4 * fs))
        n *= 10 ** (level / 20) / (np.sqrt(np.mean(n ** 2)) * 2.0)
        bursts += [n, np.zeros(int(0.2 * fs))]
    tt = np.arange(int(1.2 * fs)) / fs
    env = np.where((tt > 0.4) & (tt < 0.8), 10 ** (-6 / 20), 10 ** (-24 / 20))
    tone = env * np.sin(2 * np.pi * 220.0 * tt)
    fade = np.minimum(1.0, np.arange(len(sweep)) / (0.01 * fs))
    return np.concatenate([sweep * fade * fade[::-1], np.zeros(int(0.2 * fs)), *bursts, tone]).astype(np.float32)


def _with_mode(backend, mode: str):
    if not hasattr(backend, "mode") or not is_dataclass(backend):
        return None
    return replace(backend, mode=mode)


def _null(ref, other) -> float:
    """Null of two renders after removing any difference in reported latency."""
    a, b = ref.output, other.output
    shift = int(other.reported_latency or 0) - int(ref.reported_latency or 0)
    if shift > 0:
        b = b[shift:]
    elif shift < 0:
        a = a[-shift:]
    n = min(len(a), len(b))
    if np.array_equal(a[:n], b[:n]):
        return -math.inf
    return float(null_db(a[:n], b[:n]))


def check(backend, fs: int = 48000, block: int = 512) -> dict:
    x = signal(fs)
    tail = int(TAIL_S * fs)
    ref = render(backend, x, sample_rate=fs, block_size=block, tail=tail)
    rep = render(backend, x, sample_rate=fs, block_size=block, tail=tail)
    floor = _null(ref, rep)
    limit = ABS_LIMIT_DB if math.isinf(floor) else max(ABS_LIMIT_DB, floor + FLOOR_MARGIN_DB)
    rows = []

    def row(name: str, what: str, res) -> None:
        if res is None:
            rows.append({"name": name, "what": what, "applicable": False, "reason": "not offered by this target"})
            return
        if not res.ok:
            rows.append({"name": name, "what": what, "applicable": True, "passed": False, "null_db": None,
                         "limit_db": round(limit, 2), "reason": "the render was not clean (non-finite or truncated)"})
            return
        n = _null(ref, res)
        rows.append({"name": name, "what": what, "applicable": True, "passed": bool(n <= limit),
                     "null_db": None if math.isinf(n) else round(n, 2), "limit_db": round(limit, 2)})

    for name, size in (("block_small", SMALL_BLOCK), ("block_large", LARGE_BLOCK)):
        try:
            res = render(backend, x, sample_rate=fs, block_size=size, tail=tail)
        except RenderUnsupported:
            res = None
        row(name, f"offline, block {size} against block {block}", res)
    rt = _with_mode(backend, "realtime")
    res = None
    if rt is not None:
        try:
            res = render(rt, x, sample_rate=fs, block_size=block, tail=tail)
        except RenderUnsupported:
            res = None
    row("mode_realtime", f"real-time mode against offline, block {block}", res)
    return {"reference": {"mode": "offline", "block_size": block, "sample_rate_hz": fs},
            "repeat_null_db": None if math.isinf(floor) else round(floor, 2),
            "limit_db": round(limit, 2), "rows": rows,
            "consistent": all(r.get("passed", True) for r in rows)}
