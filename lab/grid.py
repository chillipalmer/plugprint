"""Settings grids: one knob of a catalogued plugin captured at several values.

A grid point is an ordinary capture whose target is a grid label such as
P002-drive40 (see `catalogue.set_grid`). Every point is rendered from the same
dataset settings, so all points share the same input signals and only the
knob differs. Whole settings are held out as the sealed test: a fit view
never opens a held-out setting's capture, whatever split is asked for, and
an exam view opens only the test split of every setting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import catalogue, records
from .dataset import SplitLocked


class GridError(ValueError):
    pass


@dataclass(frozen=True)
class Point:
    label: str
    value: int
    role: str            # "fit" or "held_out"
    capture_id: str | None


def latest_captures(labels: list[str]) -> dict[str, str]:
    """The newest capture of each plugin label, by creation time."""
    want = set(labels)
    best: dict[str, tuple[str, str]] = {}
    for rec in records.iter_records("captures"):
        t = rec.get("target", {})
        ref = t.get("ref")
        if t.get("kind") != "plugin" or ref not in want:
            continue
        key = (rec.get("created_utc", ""), rec["id"])
        if ref not in best or key > best[ref]:
            best[ref] = key
    return {ref: v[1] for ref, v in best.items()}


def points(pid: str, knob: str, captures: dict[str, str] | None = None) -> list[Point]:
    """The grid's settings with the capture found for each (None if not yet
    captured)."""
    pts = catalogue.grid_points(pid, knob)
    found = latest_captures([p["label"] for p in pts]) if captures is None else captures
    return [Point(p["label"], p["value"], p["role"], found.get(p["label"])) for p in pts]


def _signal_keys(rec: dict) -> dict:
    """Per split, the signal ids and input audio of a capture."""
    return {split: [(i["signal_id"], i["input"].rsplit("/", 1)[1]) for i in items]
            for split, items in rec["splits"].items()}


def check_shared(pts: list[Point]) -> list[str]:
    """Problems that stop the grid being fitted as one dataset: settings not
    captured yet, or captures whose input signals differ."""
    problems = [f"{p.label} has no capture yet" for p in pts if p.capture_id is None]
    have = [p for p in pts if p.capture_id is not None]
    if len(have) < 2:
        return problems
    ref = _signal_keys(records.read_record("captures", have[0].capture_id))
    for p in have[1:]:
        if _signal_keys(records.read_record("captures", p.capture_id)) != ref:
            problems.append(f"{p.label} was captured from different signals than {have[0].label}; "
                            "capture every setting with the same dataset settings")
    return problems


#: which settings and splits each purpose may open
ALLOWED = {
    "fit": ({"fit"}, ("train", "dev")),
    "exam": ({"fit", "held_out"}, ("test",)),
}


class GridView:
    """Loads grid pairs with the knob value of each, refusing what the
    purpose may not open: fitting sees only the fit settings' train and dev
    splits; the exam sees only test splits (held-out settings above all)."""

    def __init__(self, pts: list[Point], purpose: str):
        if purpose not in ALLOWED:
            raise ValueError(f"purpose must be one of {', '.join(ALLOWED)}")
        missing = [p.label for p in pts if p.capture_id is None]
        if missing:
            raise GridError(f"not captured yet: {', '.join(missing)}")
        self.points = list(pts)
        self.purpose = purpose

    def settings(self) -> list[Point]:
        roles, _ = ALLOWED[self.purpose]
        return [p for p in self.points if p.role in roles]

    def pairs(self, split: str, label: str | None = None) -> list[tuple[np.ndarray, np.ndarray, int, int]]:
        """(input, output, warm-up samples, knob value) for one split of every
        setting the purpose may open, or of one setting."""
        roles, splits = ALLOWED[self.purpose]
        if split not in splits:
            raise SplitLocked(f"a grid {self.purpose} view cannot open the {split} split")
        chosen = self.points if label is None else [p for p in self.points if p.label == label]
        if label is not None and not chosen:
            raise GridError(f"{label} is not on this grid")
        out = []
        for p in chosen:
            if p.role not in roles:
                if label is None:
                    continue
                raise SplitLocked(f"{p.label} is a held-out setting: a {self.purpose} view cannot open it")
            rec = records.read_record("captures", p.capture_id)
            for item in rec["splits"][split]:
                x, _ = records.get_audio(item["input"].rsplit("/", 1)[1][:-4])
                y, _ = records.get_audio(item["output"].rsplit("/", 1)[1][:-4])
                out.append((x.astype(np.float64), y.astype(np.float64), int(item.get("warmup", 0)), p.value))
        return out
