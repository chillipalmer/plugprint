"""Move a capture between machines as one file.

A capture is made where the plugin runs and fitted where the compute is, so
`pack` writes the capture record, its experiment records, every audio and
array blob they name, and the target's settings file into one archive, and
`unpack` puts them into another data root. Archives hold personal captures:
they stay in data roots and are never committed.
"""
from __future__ import annotations

import io
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

from . import records

_BLOB = re.compile(r"^blobs/[0-9a-f]{2}/[0-9a-f]{64}\.(?:wav|npz)$")
_RECORD = re.compile(r"^records/(?:captures|experiments)/(?:cap|exp)_[0-9A-Za-z]+\.json$")
_TARGET = re.compile(r"^targets/[A-Za-z0-9][A-Za-z0-9_.-]*\.json$")


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def capture_members(capture_id: str) -> list[str]:
    """Data-root-relative paths of everything a capture needs."""
    cap = records.read_record("captures", capture_id)
    members = [f"records/captures/{capture_id}.json"]
    docs = [cap]
    for exp_id in cap.get("experiments", []):
        members.append(f"records/experiments/{exp_id}.json")
        docs.append(records.read_record("experiments", exp_id))
    blobs = sorted({s for d in docs for s in _strings(d) if _BLOB.match(s)})
    members += blobs
    target = f"targets/{cap['target']['ref']}.json"
    if (records.data_root() / target).exists():
        members.append(target)
    return members


def pack(capture_id: str, destination: str | Path) -> Path:
    dest = Path(destination)
    if dest.is_dir():
        dest = dest / f"{capture_id}.tar"
    root = records.data_root()
    with tarfile.open(dest, "w") as tar:
        for rel in capture_members(capture_id):
            tar.add(root / rel, arcname=rel, recursive=False)
    return dest


def unpack(archive: str | Path) -> str:
    """Copy an archive into the data root and return its capture id. Only the
    file kinds `pack` writes are accepted, and every blob is checked against
    its hash before it is kept."""
    import hashlib

    root = records.data_root()
    capture_id = None
    with tarfile.open(archive, "r") as tar:
        members = tar.getmembers()
        for m in members:
            name = PurePosixPath(m.name).as_posix()
            if not m.isfile() or not (_BLOB.match(name) or _RECORD.match(name) or _TARGET.match(name)):
                raise records.RecordError(f"unexpected archive member {m.name!r}")
        for m in members:
            data = tar.extractfile(m).read()
            name = m.name
            if _BLOB.match(name):
                sha = PurePosixPath(name).stem
                if name.endswith(".npz"):
                    ok = hashlib.sha256(data).hexdigest() == sha
                else:
                    import soundfile as sf
                    x, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
                    ok = records.audio_sha256(x) == sha
                if not ok:
                    raise records.RecordError(f"blob {sha[:12]} does not match its hash")
            elif _RECORD.match(name):
                records.validate(json.loads(data))
                if name.startswith("records/captures/"):
                    if capture_id is not None:
                        raise records.RecordError("an archive holds one capture")
                    capture_id = PurePosixPath(name).stem
            out = root / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
    if capture_id is None:
        raise records.RecordError("no capture in the archive")
    return capture_id


__all__ = ["capture_members", "pack", "unpack"]
