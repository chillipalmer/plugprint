"""The render interface shared by every backend.

A backend creates fresh instances of one target at a given sample rate. The
lab drives instances block by block, offline, mono in and mono out, and sees
nothing else about the target: exactly what a plugin host offers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class RenderError(RuntimeError):
    """The target returned more samples than it was given: a broken host or
    plugin, never something to cut short quietly."""


class RenderCrash(RenderError):
    """The target crashed or hung part way through a render. Its state is
    lost; a render from a fresh instance may still succeed."""


class RenderUnsupported(RenderError):
    """The target refused a configuration (a sample rate, block size or bus
    layout) when an instance was created. Nothing was rendered."""


@dataclass(frozen=True)
class TargetRef:
    kind: str          # "benchmark" or "plugin"
    ref: str
    version: str
    provenance: str    # "benchmark" or "third_party"

    def as_record(self) -> dict:
        return {"kind": self.kind, "ref": self.ref, "version": self.version, "provenance": self.provenance}


class RenderInstance(Protocol):
    reported_latency: int | None

    def process_block(self, block: np.ndarray) -> np.ndarray: ...


class RenderBackend(Protocol):
    target: TargetRef

    def new_instance(self, sample_rate: int) -> RenderInstance: ...


@dataclass
class RenderResult:
    output: np.ndarray
    non_finite: int
    truncated: bool
    reported_latency: int | None
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.non_finite == 0 and not self.truncated


def render(backend: RenderBackend, x: np.ndarray, *, sample_rate: int = 48000, block_size: int = 512,
           tail: int = 0, instance: RenderInstance | None = None, retries: int = 1) -> RenderResult:
    """Render x (plus `tail` samples of silence) through a fresh instance.

    If the target crashes or hangs, the whole render is repeated from a new
    instance, up to `retries` times; the result's info says how many were
    needed. Pass `instance` to continue an existing instance's history
    instead (never retried: its history cannot be rebuilt).
    """
    if instance is not None:
        return _render_once(backend, x, sample_rate, block_size, tail, instance)
    for attempt in range(retries + 1):
        try:
            res = _render_once(backend, x, sample_rate, block_size, tail, None)
        except RenderCrash:
            if attempt == retries:
                raise
            continue
        res.info["retries"] = attempt
        return res
    raise AssertionError("unreachable")


def _render_once(backend, x, sample_rate, block_size, tail, instance) -> RenderResult:
    inst = instance if instance is not None else backend.new_instance(sample_rate)
    src = np.concatenate([np.asarray(x, np.float32), np.zeros(tail, np.float32)])
    out = np.empty(len(src), np.float32)
    produced = 0
    for start in range(0, len(src), block_size):
        block = src[start:start + block_size]
        y = np.asarray(inst.process_block(block), np.float32).reshape(-1)
        if len(y) > len(block):
            raise RenderError(f"block at sample {start}: {len(y)} samples returned for {len(block)} given")
        n = len(y)
        out[start:start + n] = y[:n]
        produced += n
        if n < len(block):
            break
    truncated = produced < len(src)
    if truncated:
        out[produced:] = 0.0
    non_finite = int(np.count_nonzero(~np.isfinite(out)))
    if non_finite:
        out = np.where(np.isfinite(out), out, 0.0).astype(np.float32)
    return RenderResult(out, non_finite, truncated, inst.reported_latency)


def open_backend(kind: str, ref: str) -> RenderBackend:
    if kind == "benchmark":
        from .benchmark_backend import BenchmarkBackend
        return BenchmarkBackend(ref)
    raise ValueError(f"no render backend for {kind!r} yet; the plugin host arrives in M1b")
