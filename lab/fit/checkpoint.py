"""Resumable refinement: after each round, the loop's state and its best
model so far are saved under the data root, so a run that is stopped (the
machine restarts, the process is killed) picks up after the last finished
round instead of starting again. A checkpoint is only used by the same code
version on the same capture."""
from __future__ import annotations

import json

from .. import records

DIR = "checkpoints"


def _path(key: str):
    if not key.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"bad checkpoint key {key!r}")
    d = records.data_root() / DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def usable() -> bool:
    """A checkpoint written by uncommitted code could silently mix two
    versions of the fitting code, so dirty trees never resume."""
    v = records.code_version()
    return v.startswith("git:") and not v.endswith("+dirty")


def load(key: str) -> dict | None:
    p = _path(key)
    if not usable() or not p.is_file():
        return None
    state = json.loads(p.read_text(encoding="utf-8"))
    return state if state.get("code_version") == records.code_version() else None


def save(key: str, state: dict) -> None:
    if not usable():
        return
    p = _path(key)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**state, "code_version": records.code_version()}, indent=1), encoding="utf-8")
    tmp.replace(p)


def clear(key: str) -> None:
    p = _path(key)
    if p.is_file():
        p.unlink()
