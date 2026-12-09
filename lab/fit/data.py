"""Training material for the fit stage, built from a fit-only dataset view."""
from __future__ import annotations

import numpy as np

from ..analysis.core import esr
from ..dataset import DatasetView


def aligned_pairs(view: DatasetView, split: str, model_latency: int):
    """(x, y, first_scored_sample) with y delayed by the model's internal latency."""
    out = []
    for x, y, warm in view.pairs(split):
        if model_latency:
            y = np.concatenate([np.zeros(model_latency), y[:-model_latency]])
        out.append((x, y, warm + model_latency))
    return out


def level_balance(y: np.ndarray, fs: int, window_s: float = 0.02, floor: float = 1e-3) -> np.ndarray:
    """Per-sample weight 1 / local RMS of the target, so quiet passages count as
    much as loud ones (the squared error becomes a local relative error)."""
    n = max(1, int(window_s * fs))
    env = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, mode="same"))
    return 1.0 / np.maximum(env, floor)


def chunks(pairs, seconds: float, chunk_s: float, context: int, fs: int, seed: int = 0,
           balance: bool = False, rank: str = "peak"):
    """Chunks of training pairs, each with `context` leading samples that are
    rendered but not scored. Returns (x, y, mask) triples.

    Half the chunks are the loudest of a random candidate pool, so the fit sees
    the full level range; the rest are random. `rank` is "peak" or "rms": a
    stateful target's level detector responds to sustained level, which
    the peak alone does not find.
    """
    rng = np.random.default_rng(seed)
    n = int(chunk_s * fs)
    count = max(1, int(round(seconds / chunk_s)))
    candidates = []
    for _ in range(max(8 * count, 32)):
        k = int(rng.integers(len(pairs)))
        x, _, first = pairs[k]
        hi = len(x) - n
        start = int(rng.integers(first, hi)) if hi > first else first
        seg = x[start:start + n]
        loudness = float(np.max(np.abs(seg))) if rank == "peak" else float(np.sqrt(np.mean(seg ** 2)))
        candidates.append((loudness, k, start))
    loud = sorted(candidates, reverse=True)[: count // 2]
    rest = [c for c in candidates if c not in loud][: count - len(loud)]
    out = []
    for _, k, start in loud + rest:
        x, y, first = pairs[k]
        a = max(0, start - context)
        xs, ys = x[a:start + n], y[a:start + n]
        mask = np.zeros(len(xs))
        mask[start - a:] = 1.0
        if balance:
            mask *= level_balance(ys, fs)
        out.append((xs, ys, mask))
    return out


def dev_esr(model, pairs) -> float:
    """ESR over all scored samples of the given pairs, from fresh model state."""
    num = den = 0.0
    for x, y, first in pairs:
        p = model.process(x)
        num += float(np.sum((y[first:] - p[first:]) ** 2))
        den += float(np.sum(y[first:] ** 2))
    return num / den if den > 0 else float("inf")


__all__ = ["aligned_pairs", "chunks", "dev_esr", "esr"]
