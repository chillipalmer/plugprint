"""Model packages: data only (JSON manifest plus a safetensors weight file).

Import checks the manifest schema, the weight file's hash and size, every
tensor's name and shape, and the sample rate, before any weights are used.
Nothing is ever deserialised as code.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load as st_load
from safetensors.numpy import save as st_save

from .. import records
from ..models import model_from_parts
from ..models.base import Model

MAX_WEIGHTS_BYTES = 64 * 1024 * 1024
MANIFEST = "model.json"
WEIGHTS = "weights.safetensors"


class PackageError(ValueError):
    pass


def _dir(model_id: str) -> Path:
    return records.data_root() / "models" / model_id


def max_input_peak(capture: dict) -> float:
    """Largest input peak the model was trained and validated on: +6 dBFS
    (2.0) when the target had headroom for the +6 dBFS tones, else 0 dBFS."""
    return 2.0 if capture.get("profile", {}).get("headroom_ok") else 1.0


def clone_latency(model: Model, profile: dict) -> tuple[int, int]:
    """(declared latency, extra output delay) for a clone, so that after a host
    compensates the declared latency the clone lines up with its target
    exactly as the target lines up after compensating its own report.

    The model was fitted on output shifted by the alignment and adds its own
    latency on top; any part of the target's delay it does not cover is added
    as plain delay, never declared, so delay that belongs to the effect stays
    in the effect."""
    reported = int(profile.get("reported_latency_samples") or 0)
    k = reported - int(profile["latency_samples"]) + int(model.latency)
    return max(k, 0), max(-k, 0)


def save_package(model: Model, *, capture: dict, config_extra: dict | None = None) -> dict:
    tensors = {k: np.ascontiguousarray(v, np.float64) for k, v in model.tensors().items()}
    blob = st_save(tensors)
    manifest = {
        "schema": "plugprint.model_package/1", "id": records.new_id("mdl"), "created_utc": records.utc_now(),
        "code_version": records.code_version(), "family": model.family, "sample_rate_hz": model.sample_rate,
        "latency_samples": clone_latency(model, capture["profile"])[0],
        "extra_delay_samples": clone_latency(model, capture["profile"])[1],
        "oversampling": int(model.oversampling), "provenance": capture["target"]["provenance"],
        "capture_id": capture["id"], "tensors": {k: list(v.shape) for k, v in tensors.items()},
        "weights_sha256": hashlib.sha256(blob).hexdigest(),
        "config": {**model.config(), **(config_extra or {})},
        "runtime_limits": {"max_input_peak": max_input_peak(capture), "valid_sample_rates_hz": [model.sample_rate]},
    }
    records.validate(manifest)
    d = _dir(manifest["id"])
    d.mkdir(parents=True, exist_ok=True)
    (d / WEIGHTS).write_bytes(blob)
    (d / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_package(source: str | Path, sample_rate: int | None = None) -> tuple[dict, Model]:
    """Load by model id (from the data root) or from a package directory."""
    d = Path(source)
    if not (d / MANIFEST).is_file():
        d = _dir(str(source))
    try:
        manifest = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageError(f"unreadable manifest: {exc}") from exc
    try:
        records.validate(manifest)
    except records.RecordError as exc:
        raise PackageError(str(exc)) from exc
    wpath = d / WEIGHTS
    size = wpath.stat().st_size
    if size > MAX_WEIGHTS_BYTES:
        raise PackageError(f"weights file is {size} bytes, limit {MAX_WEIGHTS_BYTES}")
    blob = wpath.read_bytes()
    if hashlib.sha256(blob).hexdigest() != manifest["weights_sha256"]:
        raise PackageError("weights file does not match the manifest hash")
    if sample_rate is not None and sample_rate != manifest["sample_rate_hz"]:
        raise PackageError(f"package is valid at {manifest['sample_rate_hz']} Hz only")
    tensors = st_load(blob)
    if set(tensors) != set(manifest["tensors"]):
        raise PackageError("tensor names do not match the manifest")
    for name, shape in manifest["tensors"].items():
        if list(tensors[name].shape) != shape or tensors[name].dtype != np.float64:
            raise PackageError(f"tensor {name} does not match the manifest")
        if not np.all(np.isfinite(tensors[name])):
            raise PackageError(f"tensor {name} holds non-finite values")
    try:
        model = model_from_parts(manifest["family"], manifest["sample_rate_hz"], manifest["config"], tensors)
    except (KeyError, ValueError) as exc:
        raise PackageError(f"package does not describe a valid model: {exc}") from exc
    return manifest, model


def export_package(model_id: str, destination: str | Path, *, allow_third_party: bool = False) -> Path:
    """Copy a package out of the data root. Third-party packages are refused
    unless the owner overrides it for this file."""
    manifest, _ = load_package(model_id)
    if manifest["provenance"] == "third_party" and not allow_third_party:
        raise PackageError("third-party package: export refused without an explicit per-file override")
    dest = Path(destination).expanduser().resolve()
    if dest == records.REPO_ROOT or records.REPO_ROOT in dest.parents:
        raise PackageError("packages are never exported into the repository")
    out = dest / manifest["id"]
    out.mkdir(parents=True, exist_ok=False)
    for name in (MANIFEST, WEIGHTS):
        shutil.copyfile(_dir(model_id) / name, out / name)
    return out
