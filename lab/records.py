"""Records, the data root and the content-addressed blob store.

Every record is a versioned JSON document validated against schema/ before it
is written. Audio and arrays live beside records as content-addressed files
named by the SHA-256 of their contents. All paths stored in records are
relative to the data root, and the data root is never inside the repository.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import subprocess
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import jsonschema
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_DIR = REPO_ROOT / "schema"

SCHEMA_FILES = {
    "plugprint.experiment/1": "experiment.schema.json",
    "plugprint.capture/1": "capture.schema.json",
    "plugprint.model_package/1": "model_package.schema.json",
    "plugprint.report/1": "report.schema.json",
}

RECORD_DIRS = {
    "plugprint.experiment/1": "experiments",
    "plugprint.capture/1": "captures",
    "plugprint.model_package/1": "models",
    "plugprint.report/1": "reports",
}

_ABSOLUTE = re.compile(r"^(?:/|~|[A-Za-z]:[\\/]|\\\\)")


class RecordError(ValueError):
    pass


# ---------------------------------------------------------------- data root


def data_root() -> Path:
    env = os.environ.get("PLUGPRINT_DATA")
    root = (Path(env).expanduser() if env else Path.home() / ".plugprint").resolve()
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        raise RecordError("the data root must be outside the repository")
    root.mkdir(parents=True, exist_ok=True)
    return root


def relative(path: Path | str) -> str:
    """Return a data-root-relative POSIX path, refusing anything outside it."""
    p = Path(path)
    if not p.is_absolute():
        p = data_root() / p
    try:
        rel = p.resolve().relative_to(data_root())
    except ValueError as exc:
        raise RecordError("path is outside the data root") from exc
    return PurePosixPath(rel).as_posix()


def resolve(rel: str) -> Path:
    if _ABSOLUTE.match(rel) or ".." in PurePosixPath(rel).parts:
        raise RecordError(f"record paths must be relative to the data root: {rel!r}")
    return data_root() / rel


# ---------------------------------------------------------------- identity


def new_id(prefix: str) -> str:
    stamp = np.base_repr(time.time_ns() // 1_000_000, 36)
    return f"{prefix}_{stamp}{secrets.token_hex(4)}"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@lru_cache(maxsize=1)
def code_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, check=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, check=True, text=True).stdout.strip()
        return f"git:{sha}" + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


# ---------------------------------------------------------------- validation


@lru_cache(maxsize=None)
def _schema(name: str) -> dict:
    try:
        file_name = SCHEMA_FILES[name]
    except KeyError as exc:
        raise RecordError(f"unknown record schema {name!r}") from exc
    return json.loads((SCHEMA_DIR / file_name).read_text(encoding="utf-8"))


def _walk_strings(obj: Any, path: str = "$"):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_strings(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk_strings(v, f"{path}[{i}]")


def validate(record: dict) -> None:
    schema = _schema(record.get("schema", ""))
    try:
        jsonschema.validate(record, schema, format_checker=jsonschema.FormatChecker())
    except jsonschema.ValidationError as exc:
        raise RecordError(f"{record.get('schema')}: {exc.message} at {list(exc.absolute_path)}") from exc
    for where, value in _walk_strings(record):
        if _ABSOLUTE.match(value) or re.search(r"(?:^|[\s\"'])/(?:home|Users)/", value):
            raise RecordError(f"absolute path in record at {where}")


def write_record(record: dict) -> Path:
    validate(record)
    sub = RECORD_DIRS[record["schema"]]
    path = data_root() / "records" / sub / f"{record['id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def read_record(kind_or_schema: str, record_id: str) -> dict:
    sub = RECORD_DIRS.get(kind_or_schema, kind_or_schema)
    path = data_root() / "records" / sub / f"{record_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    validate(record)
    return record


def iter_records(kind_or_schema: str):
    """Every stored record of one kind, unvalidated, in file-name order."""
    sub = RECORD_DIRS.get(kind_or_schema, kind_or_schema)
    folder = data_root() / "records" / sub
    if not folder.is_dir():
        return
    for path in sorted(folder.glob("*.json")):
        try:
            yield json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue


# ---------------------------------------------------------------- blob store


def audio_sha256(samples: np.ndarray) -> str:
    """Hash of the float32 little-endian samples: the identity of a signal."""
    return hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4").tobytes()).hexdigest()


def put_audio(samples: np.ndarray, sample_rate: int) -> str:
    import soundfile as sf

    x = np.ascontiguousarray(samples, dtype=np.float32)
    sha = audio_sha256(x)
    path = data_root() / "blobs" / sha[:2] / f"{sha}.wav"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        sf.write(tmp, x, sample_rate, subtype="FLOAT", format="WAV")
        tmp.replace(path)
    return sha


def get_audio(sha: str) -> tuple[np.ndarray, int]:
    import soundfile as sf

    path = data_root() / "blobs" / sha[:2] / f"{sha}.wav"
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio_sha256(x) != sha:
        raise RecordError(f"blob {sha[:12]} is corrupt")
    return x, sr


def put_arrays(arrays: dict[str, np.ndarray]) -> str:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in sorted(arrays.items())})
    data = buf.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    path = data_root() / "blobs" / sha[:2] / f"{sha}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return sha


def get_arrays(sha: str) -> dict[str, np.ndarray]:
    path = data_root() / "blobs" / sha[:2] / f"{sha}.npz"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise RecordError(f"blob {sha[:12]} is corrupt")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
