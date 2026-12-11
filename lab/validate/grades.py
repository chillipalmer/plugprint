"""Fidelity grades: how close a clone is, as a test-split ESR limit.

A grade never asks for better than the target matches itself: each limit is
raised to FLOOR_FACTOR times the target's repeatability floor (the worst
null between identical renders, as an ESR) when that is larger. A
bit-identical target has no floor, so its limits stand as written.
"""
from __future__ import annotations

import math

#: best first; the numbers are the approved M2 limits
GRADES = (("reference", 1e-5), ("transparent", 1e-4), ("close", 1e-3), ("functional", 1e-2))
FLOOR_FACTOR = 4.0


def floor_esr(floor_db: float | None) -> float:
    """The repeatability floor (a null in dB) as an ESR; 0 when bit-identical."""
    if floor_db is None or not math.isfinite(floor_db) or floor_db <= -400.0:
        return 0.0
    return 10 ** (floor_db / 10)


def limits(floor_db: float | None) -> dict[str, float]:
    f = FLOOR_FACTOR * floor_esr(floor_db)
    return {name: max(limit, f) for name, limit in GRADES}


def limit(name: str, floor_db: float | None) -> float:
    lim = limits(floor_db)
    if name not in lim:
        raise ValueError(f"unknown grade '{name}'; grades are {', '.join(n for n, _ in GRADES)}")
    return lim[name]


def grade(test_esr: float, floor_db: float | None) -> dict:
    """The best grade the test ESR meets, the effective limits, and which
    limits the floor raised."""
    lim = limits(floor_db)
    capped = [name for name, base in GRADES if lim[name] > base]
    name = next((n for n, _ in GRADES if test_esr <= lim[n]), None)
    return {"name": name, "limits": lim, "capped_by_floor": capped, "floor_esr": floor_esr(floor_db)}
