"""The verdict from check rows, and pooled ESR on one split. Shared by the
final exam (lab.validate.run) and the adaptive diagnostics (lab.diagnose),
which must not import the exam."""
from __future__ import annotations

import math

import numpy as np

from ..dataset import DatasetView
from ..models.base import Model
from .thresholds import VERDICT


def split_esr(model: Model, view: DatasetView, split: str, latency_offset: int,
              levels: list | None = None) -> tuple[float, list]:
    """Pooled and per-segment ESR. Pass `levels` to collect each segment's
    target RMS level in dBFS, so quiet segments can be reported apart: the
    pooled ESR is dominated by the loud ones."""
    num = den = 0.0
    per_segment = []
    for x, y, warm in view.pairs(split):
        p = model.process(x)
        if latency_offset:
            p = p[latency_offset:]
            y = y[:len(p)]
        a, b = y[warm:], p[warm:len(y)]
        e = float(np.sum((a - b) ** 2))
        d = float(np.sum(a ** 2))
        num, den = num + e, den + d
        per_segment.append(e / d if d else math.inf)
        if levels is not None:
            levels.append(10 * math.log10(max(d / max(len(a), 1), 1e-30)))
    return (num / den if den else math.inf), per_segment


def decide(rows: list[dict], history: list[float], budget_exhausted: bool, stalled: bool = False,
           segments: list[tuple[float, float]] | None = None) -> dict:
    """The verdict from the check rows and how fitting ended.

    pass / pass_with_limits: every core row passes (secondary misses listed).
    partially_modelled: only the test ESR fails among the core rows, and some
        test segments meet the ESR limit while others do not.
    budget_exhausted: a core row fails and the compute budget ran out.
    inconclusive: a core row fails and every model family tried stopped
        improving; better families may exist, so nothing is ruled out.
    fail: a core row fails while fitting was still improving or had budget.
    (unmodellable is reserved for profile verdicts: see profile_verdict.)
    `segments` is (ESR, RMS level dBFS) per test segment.
    """
    applicable = [r for r in rows if r["applicable"]]
    core_fail = [r for r in applicable if r["core"] and not r["passed"]]
    secondary_fail = [r for r in applicable if not r["core"] and not r["passed"]]
    limitations = [r["note"] for r in applicable if "limitation" in r.get("note", "")]
    base = {"failing_property": None, "suggested_mode": None}
    if not core_fail and not secondary_fail:
        return {"outcome": "pass", "reasons": ["every applicable threshold met"], "limitations": limitations, **base}
    if not core_fail:
        reasons = [_reason(r, "exceeds") for r in secondary_fail]
        return {"outcome": "pass_with_limits", "reasons": reasons, "limitations": limitations + reasons, **base}
    reasons = [_reason(r, "misses") for r in core_fail]
    how = ("the compute budget ran out" if budget_exhausted else
           "every model family tried stopped improving" if stalled else
           "dev ESR is still improving by more than 10% per round" if _still_improving(history) else
           "compute budget not yet used")
    esr_row = next((r for r in core_fail if r["name"] == "esr_test"), None)
    if esr_row is not None and len(core_fail) == 1 and segments:
        good = [lv for e, lv in segments if e <= esr_row["limit"]]
        bad = [lv for e, lv in segments if e > esr_row["limit"]]
        if good and bad:
            part = (f"{len(good)} of {len(segments)} test segments meet the ESR limit "
                    f"(levels {min(good):.0f} to {max(good):.0f} dBFS); the others are at "
                    f"{min(bad):.0f} to {max(bad):.0f} dBFS")
            return {"outcome": "partially_modelled", "reasons": reasons + [part, how],
                    "limitations": limitations + [part], **base}
    if budget_exhausted:
        return {"outcome": "budget_exhausted", "reasons": reasons + [how], "limitations": limitations,
                "evidence": {"dev_esr_history": history}, "failing_property": None,
                "suggested_mode": "a larger compute budget"}
    if stalled:
        return {"outcome": "inconclusive", "reasons": reasons + [how], "limitations": limitations,
                "evidence": {"dev_esr_history": history}, "failing_property": None,
                "suggested_mode": "a richer model family or targeted experiments"}
    return {"outcome": "fail", "reasons": reasons + [how], "limitations": limitations, **base}


def _still_improving(history: list[float]) -> bool:
    if len(history) < 2:
        return True
    last = history[-1]
    prev = history[-2]
    return prev > 0 and (prev - last) / prev > VERDICT["stall_improvement"]


def _reason(r: dict, verb: str) -> str:
    """Why a row failed. When its value is inside its limit, another part
    of the row failed (its note says which), so the value is not quoted as
    the miss."""
    v, lim = r.get("value"), r.get("limit")
    inside = isinstance(v, (int, float)) and isinstance(lim, (int, float)) and not isinstance(v, bool) and abs(v) <= lim
    if inside:
        text = f"{r['name']} fails" + (f": {r['note']}" if r.get("note") else "")
    else:
        text = f"{r['name']} {v} {verb} {lim}"
    return text + (f" ({r['failing']})" if r.get("failing") else "")
