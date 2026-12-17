"""Fidelity grades: how close a clone is.

Two grades are reported side by side, and neither hides the other:

* the absolute grade uses the fixed limits below, whatever the target's
  repeatability, so a noisy target cannot earn an absolute reference grade;
* the repeatability-relative grade raises each limit to FLOOR_FACTOR times
  the target's repeatability floor (the worst null between identical
  renders, as an ESR) when that is larger: a clone is never asked to match
  the target better than the target matches itself. A bit-identical target
  has no floor, so its two grades agree.

A grade covers more than ESR. The exam's harmonic, phase, magnitude,
transfer, intermodulation and dynamics rows each get a grade too, from how
far inside its pass limit the row's error is (ASPECT_SCALE), and the
headline grade is the worst of ESR and those aspects.

Transparent and reference are numeric tiers, not proof that nobody can hear
a difference. They are only given when a blind listening record for the
model (lab.validate.listening) shows listeners could not tell clone from
target; otherwise the headline is capped at close and the report says which
tier is awaiting a listening test.

Precision targets beyond reference (-60, -80 and -100 dB ESR) are reported
as the deepest one the absolute test ESR meets. They are targets, not
grades.
"""
from __future__ import annotations

import math

#: best first; the numbers are the approved M2 limits (test ESR)
GRADES = (("reference", 1e-5), ("transparent", 1e-4), ("close", 1e-3), ("functional", 1e-2))
FLOOR_FACTOR = 4.0
#: grades that claim more than numbers can show
NEEDS_LISTENING = ("reference", "transparent")
#: an aspect row's error, as a fraction of its pass limit, allowed per grade
ASPECT_SCALE = {"reference": 0.25, "transparent": 0.5, "close": 1.0, "functional": 2.0}
ASPECT_ROWS = ("magnitude_error_db", "phase_error_deg", "harmonics_db", "added_harmonics_db", "thd_db",
               "intermodulation_db", "transfer_curve_fs", "dynamics_timing_rel")
PRECISION_DB = (60.0, 80.0, 100.0)

_ORDER = [n for n, _ in GRADES]


def floor_esr(floor_db: float | None) -> float:
    """The repeatability floor (a null in dB) as an ESR; 0 when bit-identical."""
    if floor_db is None or not math.isfinite(floor_db) or floor_db <= -400.0:
        return 0.0
    return 10 ** (floor_db / 10)


def limits(floor_db: float | None) -> dict[str, float]:
    """Repeatability-relative limits: each raised to the floor allowance."""
    f = FLOOR_FACTOR * floor_esr(floor_db)
    return {name: max(limit, f) for name, limit in GRADES}


def limit(name: str, floor_db: float | None) -> float:
    lim = limits(floor_db)
    if name not in lim:
        raise ValueError(f"unknown grade '{name}'; grades are {', '.join(_ORDER)}")
    return lim[name]


def _by_limits(esr: float, lim: dict[str, float]) -> str | None:
    return next((n for n in _ORDER if esr <= lim[n]), None)


def worst(*names: str | None) -> str | None:
    """The lowest of some grades (None, no grade, is lowest of all)."""
    if any(n is None for n in names):
        return None
    return max(names, key=_ORDER.index) if names else None


def aspect_grades(rows: list[dict] | None) -> dict[str, str | None]:
    """A grade per applicable aspect row with a numeric value and limit."""
    out = {}
    for r in rows or []:
        if r.get("name") not in ASPECT_ROWS or not r.get("applicable", True):
            continue
        try:
            v, lim = float(r.get("value")), float(r.get("limit"))
        except (TypeError, ValueError):
            continue
        if isinstance(r.get("value"), bool) or not (math.isfinite(v) and math.isfinite(lim)) or lim <= 0:
            continue
        frac = abs(v) / lim
        name = next((n for n in _ORDER if frac <= ASPECT_SCALE[n]), None)
        if r.get("passed") is False:
            # A row can fail on a part its value does not show (dynamics:
            # timing is the value, gain change can fail too); a failed row
            # is never better than functional.
            name = worst(name, "functional")
        out[r["name"]] = name
    return out


def precision_db(esr: float) -> float | None:
    met = [d for d in PRECISION_DB if esr <= 10 ** (-d / 10)]
    return max(met) if met else None


def _cap(name: str | None, listening_ok: bool) -> tuple[str | None, str | None]:
    """(headline, tier awaiting a listening test)."""
    if name in NEEDS_LISTENING and not listening_ok:
        return "close", name
    return name, None


def grade(test_esr: float, floor_db: float | None, rows: list[dict] | None = None,
          listening: dict | None = None) -> dict:
    """Absolute and repeatability-relative grades with the aspects behind
    them. `listening` is the model's listening verdict (lab.validate.listening),
    or None when there is none. `name` is the absolute headline."""
    rel_lim = limits(floor_db)
    abs_lim = dict(GRADES)
    aspects = aspect_grades(rows)
    esr_abs, esr_rel = _by_limits(test_esr, abs_lim), _by_limits(test_esr, rel_lim)
    numeric_abs = worst(esr_abs, *aspects.values())
    numeric_rel = worst(esr_rel, *aspects.values())
    ok = bool(listening and listening.get("transparent"))
    name, waiting = _cap(numeric_abs, ok)
    relative, waiting_rel = _cap(numeric_rel, ok)
    return {"name": name, "relative": relative, "numeric": numeric_abs, "numeric_relative": numeric_rel,
            "awaiting_listening": waiting or waiting_rel, "esr_absolute": esr_abs, "esr_relative": esr_rel,
            "aspects": aspects, "precision_db": precision_db(test_esr), "listening": listening,
            "limits": abs_lim, "relative_limits": rel_lim,
            "capped_by_floor": [n for n, base in GRADES if rel_lim[n] > base], "floor_esr": floor_esr(floor_db)}
