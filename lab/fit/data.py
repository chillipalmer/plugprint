"""Training material for the fit stage, built from a fit-only dataset view."""
from __future__ import annotations

import numpy as np

from ..analysis.core import esr
from ..dataset import DatasetView


class Pairs(list):
    """A list of (x, y, first) pairs that also says which of them are
    adaptive probes (`probes`, indices), so chunk selection always takes some
    of them: probes aim at conditions the loudest windows and random picks
    would mostly miss."""

    def __init__(self, items=(), probes=()):
        super().__init__(items)
        self.probes = list(probes)


def aligned_pairs(view: DatasetView, split: str, model_latency: int):
    """(x, y, first_scored_sample) with y delayed by the model's internal latency."""
    out = Pairs(probes=view.probe_indices(split))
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

    Half the chunks are the loudest windows of all the material (scanned on a
    half-chunk grid), so the fit sees the full level range; when the pairs
    hold adaptive probes, up to a third are probe windows, newest round first;
    the rest are random. `rank` is "peak" or "rms": a
    stateful target's level detector responds to sustained level, which
    the peak alone does not find.
    """
    rng = np.random.default_rng(seed)
    n = int(chunk_s * fs)
    count = max(1, int(round(seconds / chunk_s)))

    def measures(seg):
        return float(np.max(np.abs(seg))), float(np.sqrt(np.mean(seg ** 2)))

    # Loud half: scan every pair on a half-chunk grid, so short loud segments
    # are never missed by random sampling; take the loudest without overlap.
    # "rms" alternates between the highest-RMS and highest-peak windows: a
    # level detector needs sustained level, and the curve needs the peaks.
    grid = []
    for k, (x, _, first) in enumerate(pairs):
        hi = max(first, len(x) - n)
        for start in range(first, hi + 1, max(1, n // 2)):
            pk, rms = measures(x[start:start + n])
            grid.append((pk, rms, k, start))
    by_peak = sorted(grid, key=lambda c: -c[0])
    orders = [by_peak] if rank == "peak" else [sorted(grid, key=lambda c: -c[1]), by_peak]
    loud, pos = [], [0] * len(orders)
    while len(loud) < count // 2 and any(p < len(grid) for p in pos):
        for i, order in enumerate(orders):
            while pos[i] < len(order) and len(loud) < count // 2:
                c = order[pos[i]]
                pos[i] += 1
                if all(c[2] != k or abs(c[3] - s0) >= n for *_, k, s0 in loud):
                    loud.append(c)
                    break
    # Probe windows: round-robin over the probe pairs, newest first.
    probe = []
    idx = sorted(getattr(pairs, "probes", []), reverse=True)
    if idx:
        quota = max(1, count // 3)
        # A probe shorter than a chunk after its warm-up gives one window
        # that ends at its last sample.
        starts = {}
        for k in idx:
            first, end = pairs[k][2], len(pairs[k][0]) - n
            starts[k] = list(range(min(first, max(0, end)), max(first, end) + 1, n))
        while len(probe) < quota and any(starts.values()):
            for k in idx:
                if starts[k] and len(probe) < quota:
                    probe.append((0.0, 0.0, k, starts[k].pop(0)))
    # Random rest: anywhere in the material.
    rest = list(probe)
    for _ in range(max(0, count - len(loud) - len(probe))):
        k = int(rng.integers(len(pairs)))
        x, _, first = pairs[k]
        hi = len(x) - n
        start = int(rng.integers(first, hi)) if hi > first else first
        rest.append((0.0, 0.0, k, start))
    out = []
    for *_, k, start in loud + rest:
        x, y, first = pairs[k]
        start = min(start, max(0, len(x) - n))   # a short pair's window ends at its end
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
