"""Render backend for real plugins, through the isolated host worker.

Each instance is its own worker process (host/src/worker.cpp), so a plugin
that crashes or hangs takes down only that process. Every request has a
deadline; a missed deadline kills the worker and raises RenderError.

The worker binary is found from $PLUGPRINT_HOST, else the default build
location host/build/bin/plugprint-host. Bundle paths are passed in by the
caller and never written to records: a target is identified by its TargetRef.
"""
from __future__ import annotations

import json
import os
import select
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .base import RenderCrash, RenderError, RenderUnsupported, TargetRef

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOST = REPO_ROOT / "host" / "build" / "bin" / "plugprint-host"
PROTOCOL = 1


def host_binary() -> Path:
    env = os.environ.get("PLUGPRINT_HOST")
    return Path(env) if env else DEFAULT_HOST


class Worker:
    """One host worker process and its request/reply channel."""

    def __init__(self, binary: Path | None = None, timeout_s: float = 30.0):
        exe = Path(binary or host_binary())
        if not exe.is_file():
            raise RenderError("plugin host is not built (see host/CMakeLists.txt)")
        self.timeout_s = timeout_s
        self.proc = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0)
        self._buf = b""
        hello = self.request({"cmd": "hello"})
        if hello.get("protocol") != PROTOCOL:
            self.kill()
            raise RenderError(f"plugin host speaks protocol {hello.get('protocol')}, expected {PROTOCOL}")

    # -------------------------------------------------------------- transport

    def _read(self, n: int, deadline: float) -> bytes:
        while len(self._buf) < n:
            left = deadline - time.monotonic()
            if left <= 0:
                self.kill()
                raise RenderCrash("plugin host timed out (the plugin hung)")
            ready, _, _ = select.select([self.proc.stdout], [], [], left)
            if not ready:
                continue
            chunk = os.read(self.proc.stdout.fileno(), 1 << 20)
            if not chunk:
                code = self.proc.wait(timeout=5)
                raise RenderCrash(f"plugin host exited (code {code}): the plugin crashed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def request(self, msg: dict, payload: bytes = b"", timeout_s: float | None = None) -> dict:
        if self.proc.poll() is not None:
            raise RenderCrash("plugin host is not running")
        deadline = time.monotonic() + (timeout_s or self.timeout_s)
        try:
            self.proc.stdin.write(json.dumps(msg).encode() + b"\n" + payload)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            code = self.proc.wait(timeout=5)
            raise RenderCrash(f"plugin host exited (code {code}): the plugin crashed") from exc
        reply = json.loads(self._line(deadline))
        if not reply.get("ok"):
            raise RenderError(f"plugin host: {reply.get('error', 'unknown error')}")
        return reply

    def _line(self, deadline: float) -> bytes:
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                self.kill()
                raise RenderCrash("plugin host timed out (the plugin hung)")
            ready, _, _ = select.select([self.proc.stdout], [], [], left)
            if not ready:
                continue
            chunk = os.read(self.proc.stdout.fileno(), 1 << 20)
            if not chunk:
                code = self.proc.wait(timeout=5)
                raise RenderCrash(f"plugin host exited (code {code}): the plugin crashed")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line

    def read_samples(self, n: int, timeout_s: float | None = None) -> np.ndarray:
        deadline = time.monotonic() + (timeout_s or self.timeout_s)
        return np.frombuffer(self._read(4 * n, deadline), dtype="<f4").astype(np.float32)

    # -------------------------------------------------------------- lifecycle

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.request({"cmd": "quit"}, timeout_s=5.0)
            except RenderError:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.kill()
        for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if f:
                f.close()

    def __del__(self):  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass


def list_effects(bundle: str | os.PathLike) -> list[dict]:
    """The effect classes in a bundle: index, name, vendor, version, categories, class id."""
    w = Worker()
    try:
        return w.request({"cmd": "load", "path": str(bundle)})["classes"]
    finally:
        w.close()


class PluginInstance:
    """One plugin instance in its own worker. Mono in, mono out."""

    def __init__(self, backend: "PluginBackend", sample_rate: int):
        self.worker = Worker(timeout_s=backend.timeout_s)
        try:
            self.worker.request({"cmd": "load", "path": str(backend.bundle)})
            try:
                info = self.worker.request({"cmd": "open", "class": backend.class_index,
                                            "sample_rate": int(sample_rate), "max_block": backend.max_block,
                                            "channels": backend.channels, "mode": backend.mode})
            except RenderError as exc:
                if self.worker.proc.poll() is None and "refused" in str(exc):
                    raise RenderUnsupported(str(exc)) from exc
                raise
            if backend.state:
                self.worker.request({"cmd": "set_state", **backend.state})
            for pid, value in backend.params.items():
                self.worker.request({"cmd": "set_param", "id": int(pid), "value": float(value)})
        except RenderError:
            self.worker.kill()
            raise
        self.channels = int(info["channels"])
        self.max_block = int(info["max_block"])
        self.tail = int(info["tail"])
        self.reported_latency = int(self.worker.request({"cmd": "latency"})["latency"])
        self.lr_max_diff = 0.0
        # Plugins often glide to new parameter values over the first moments
        # after they start. Let that finish on silence before any signal, so
        # the glide is not mistaken for the effect changing over time.
        settle = int(round(backend.settle_s * sample_rate))
        if settle > 0:
            self.process_block(np.zeros(settle, np.float32))
            self.lr_max_diff = 0.0

    def process_block(self, block: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(block, dtype="<f4").reshape(-1)
        out = []
        for start in range(0, len(x), self.max_block):
            part = x[start:start + self.max_block]
            reply = self.worker.request({"cmd": "process", "n": len(part)}, part.tobytes())
            self.lr_max_diff = max(self.lr_max_diff, float(reply.get("lr_max_diff") or 0.0))
            out.append(self.worker.read_samples(len(part)))
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def params(self) -> list[dict]:
        return self.worker.request({"cmd": "params"})["params"]

    def value_of(self, pid: int, text: str) -> float:
        """The normalised value the plugin gives for a display text, such as "Off" or "-3.0"."""
        return float(self.worker.request({"cmd": "value_of", "id": int(pid), "text": str(text)})["value"])

    def set_param(self, pid: int, value: float) -> None:
        self.worker.request({"cmd": "set_param", "id": int(pid), "value": float(value)})

    def get_state(self) -> dict:
        r = self.worker.request({"cmd": "get_state"})
        return {"component": r["component"], "controller": r["controller"]}

    def set_state(self, state: dict) -> None:
        self.worker.request({"cmd": "set_state", **state})

    def close(self) -> None:
        self.worker.close()


@dataclass
class PluginBackend:
    """A plugin effect class at fixed settings.

    `state` (from PluginInstance.get_state) and `params` (id -> normalised
    value) are applied to every fresh instance, in that order, followed by
    `settle_s` seconds of silence whose output is discarded.
    """
    target: TargetRef
    bundle: Path
    class_index: int = 0
    state: dict | None = None
    params: dict = field(default_factory=dict)
    channels: str = "auto"
    max_block: int = 4096
    timeout_s: float = 30.0
    settle_s: float = 0.5      # silence rendered and discarded after settings are applied
    mode: str = "offline"      # the plugin's process mode: "offline" or "realtime"

    def new_instance(self, sample_rate: int) -> PluginInstance:
        return PluginInstance(self, sample_rate)


def find_param(params: list[dict], key: str) -> dict:
    """A parameter by id or by title (case and spacing ignored)."""
    if key.strip().isdigit():
        hits = [p for p in params if p["id"] == int(key)]
    else:
        want = " ".join(key.split()).casefold()
        hits = [p for p in params if " ".join(p["title"].split()).casefold() == want]
    if len(hits) != 1:
        raise ValueError(f"{'no' if not hits else 'more than one'} parameter matches {key!r}")
    return hits[0]


def resolve_settings(bundle: str | os.PathLike, class_index: int, texts: list[str] = (),
                     values: list[str] = (), sample_rate: int = 48000) -> tuple[dict, list[dict]]:
    """Turn "KEY=TEXT" (a display text the plugin understands) and "KEY=0.25"
    (a normalised value) settings into {id: normalised value}. Returns the
    values and the parameter list as the plugin shows it once they are set,
    so the caller can confirm each setting landed."""
    probe = PluginBackend(TargetRef("plugin", "probe", "0", "third_party"), Path(bundle), class_index)
    inst = probe.new_instance(sample_rate)
    try:
        params = inst.params()
        chosen: dict[int, float] = {}
        for item, by_text in [(t, True) for t in texts] + [(v, False) for v in values]:
            key, sep, val = item.partition("=")
            if not sep:
                raise ValueError(f"settings look like KEY=VALUE, not {item!r}")
            p = find_param(params, key)
            v = inst.value_of(p["id"], val) if by_text else float(val)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{key!r}: normalised values run from 0 to 1")
            inst.set_param(p["id"], v)
            chosen[int(p["id"])] = v
        return chosen, inst.params()
    finally:
        inst.close()
