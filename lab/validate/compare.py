"""Compare a clone's measurement with its target's, row by row."""
from __future__ import annotations

import math

import numpy as np

from ..analysis import core as A
from ..measure import Measurement
from .thresholds import CLONE


def _check(name, value, limit, passed, core=False, note="", applicable=True, failing=None, conditions=None):
    """A check row. `failing` is a description, or the failing (frequency,
    level) conditions, which are then described and also kept as
    `conditions` (adaptive experiments aim probes at them)."""
    if isinstance(failing, list):
        conditions, failing = failing, summarise_range(failing)
    row = {"name": name, "value": _num(value), "limit": limit, "passed": bool(passed), "core": core,
           "applicable": applicable}
    if note:
        row["note"] = note
    if failing:
        row["failing"] = failing
    if conditions:
        row["conditions"] = [[_num(float(f)) if isinstance(f, (int, float)) else f, _num(float(l))]
                             for f, l in conditions]
    return row


def _num(v):
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return -400.0 if v < 0 else 400.0
        return round(v, 6)
    return v


def summarise_range(conditions: list[tuple[float, float]]) -> str:
    """Describe failing (frequency, level) conditions as a stated range."""
    if not conditions:
        return ""
    fs = sorted({c[0] for c in conditions})
    ls = sorted({c[1] for c in conditions})
    parts = []
    if fs:
        parts.append(f"{_hz(fs[0])} to {_hz(fs[-1])}" if fs[0] != fs[-1] else f"at {_hz(fs[0])}")
    if ls and not (ls[0] is None):
        parts.append(f"{ls[0]:+.0f} to {ls[-1]:+.0f} dBFS" if ls[0] != ls[-1] else f"at {ls[0]:+.0f} dBFS")
    return ", ".join(parts)


def _hz(f):
    return f"{f / 1000:.3g} kHz" if f >= 1000 else f"{f:.3g} Hz"


def compare(target: Measurement, clone: Measurement, profile: dict, family: str,
            aliasing_mode: str = "enhanced") -> list[dict]:
    """Rows comparing a clone's measurement with its target's. An authentic
    clone must match the target's alias products; an enhanced one may only
    stay below them (or below the floor)."""
    t = CLONE
    rows = []
    fs = target.config.sample_rate
    grid = np.array(target.config.freqs)
    nonlinear = family == "nonlinear"

    # Frequency response.
    levels = [min(target.sweeps)] if nonlinear else sorted(target.sweeps)
    worst_db = worst_deg = 0.0
    fail_db, fail_deg = [], []
    for lvl in levels:
        rt = A.response(target.sweeps[lvl], grid, fs, target.latency)
        rc = A.response(clone.sweeps[lvl], grid, fs, clone.latency)
        ddb = np.abs(A.db(rc) - A.db(rt))
        ddeg = np.abs(np.degrees(np.angle(rc / rt)))
        worst_db, worst_deg = max(worst_db, float(ddb.max())), max(worst_deg, float(ddeg.max()))
        fail_db += [(f, lvl) for f, d in zip(grid, ddb) if d > t["magnitude_db"]]
        fail_deg += [(f, lvl) for f, d in zip(grid, ddeg) if d > t["phase_deg"]]
    rows.append(_check("magnitude_error_db", worst_db, t["magnitude_db"], not fail_db,
                       note="small signal (-48 dBFS)" if nonlinear else "all sweep levels",
                       failing=fail_db))
    rows.append(_check("phase_error_deg", worst_deg, t["phase_deg"], not fail_deg,
                       failing=fail_deg))

    # Informational: rows are compared after each side's alignment is removed.
    rows.append(_check("alignment_samples", clone.align, target.align, True,
                       note="shift used to line output up with input for analysis"))
    # The delay an effect adds beyond what it reports is part of its sound
    # and must survive cloning; a clone may only declare more latency (which
    # a host compensates), never fold the effect's own delay into it.
    t_delay, c_delay = target.effect_delay, clone.effect_delay
    rows.append(_check("effect_delay_samples", c_delay, t_delay, abs(c_delay - t_delay) <= 1,
                       note=f"onset beyond declared latency; clone declares {clone.reported_latency}, "
                            f"target reports {target.reported_latency}"))

    # Harmonics, THD and DC from the stepped sines.
    h_db = h_deg = thd = dc = added = 0.0
    fail_h, fail_thd, fail_dc, fail_add = [], [], [], []
    for key, tr in target.tones.items():
        cr = clone.tones.get(key)
        if cr is None:
            continue
        f, lvl = key
        th, ch = tr["harmonics"], cr["harmonics"]
        dc_err = abs(cr["dc"] - tr["dc"])
        dc = max(dc, dc_err)
        if dc_err > t["dc_fs"]:
            fail_dc.append(key)
        if not nonlinear:
            continue
        fund = abs(th[0])
        for m in range(2, t["harmonic_max_order"] + 1):
            if m - 1 >= len(th) or np.isnan(th[m - 1]) or f * m > t["max_frequency_hz"]:
                continue
            if A.db(abs(th[m - 1])) - A.db(fund) < t["harmonic_floor_dbc"]:
                # The target has no such harmonic: the clone must not add one.
                if m - 1 < len(ch) and not np.isnan(ch[m - 1]):
                    over = float(A.db(abs(ch[m - 1])) - A.db(fund)) - t["harmonic_floor_dbc"]
                    added = max(added, over)
                    if over > t["added_harmonic_db"]:
                        fail_add.append(key)
                continue
            e_db = min(abs(float(A.db(abs(ch[m - 1])) - A.db(abs(th[m - 1])))), t["harmonic_gap_cap_db"])
            e_deg = abs(float(np.degrees(np.angle(ch[m - 1] / th[m - 1]))))
            h_db, h_deg = max(h_db, e_db), max(h_deg, e_deg)
            if e_db > t["harmonic_db"] or e_deg > t["harmonic_deg"]:
                fail_h.append(key)
        tt, ct = A.thd_db(th), A.thd_db(ch)
        if tt > t["harmonic_floor_dbc"]:
            thd = max(thd, abs(ct - tt))
            if abs(ct - tt) > t["thd_db"]:
                fail_thd.append(key)
    rows.append(_check("harmonics_db", h_db, t["harmonic_db"], not fail_h, applicable=nonlinear,
                       note=f"H2-H5 above {t['harmonic_floor_dbc']:.0f} dBc; phase limit {t['harmonic_deg']} deg, "
                            f"worst {h_deg:.2f} deg", failing=fail_h))
    rows.append(_check("added_harmonics_db", max(added, 0.0), t["added_harmonic_db"], not fail_add,
                       applicable=nonlinear,
                       note=f"clone harmonics above {t['harmonic_floor_dbc']:.0f} dBc where the target's are below it, "
                            "in dB over that floor", failing=fail_add))
    rows.append(_check("thd_db", thd, t["thd_db"], not fail_thd, applicable=nonlinear,
                       failing=fail_thd))
    rows.append(_check("dc_offset_fs", dc, t["dc_fs"], not fail_dc, failing=fail_dc))

    # Intermodulation.
    imd = 0.0
    fail_imd = []
    if nonlinear:
        for key, prods in target.imd.items():
            cp = clone.imd.get(key, {})
            for prod, lvl in prods.items():
                if lvl < t["imd_floor_dbc"] or prod not in cp:
                    continue
                e = abs(cp[prod] - lvl)
                imd = max(imd, e)
                if e > t["imd_db"]:
                    fail_imd.append((0.0, key[1]))
    rows.append(_check("intermodulation_db", imd, t["imd_db"], not fail_imd, applicable=nonlinear,
                       failing=summarise_range(fail_imd).split(", ")[-1] if fail_imd else "", conditions=fail_imd))

    # Static transfer curve.
    tf = 0.0
    fail_tf = []
    if nonlinear:
        for lvl, tr in target.transfer.items():
            if lvl not in clone.transfer:
                continue
            e = float(np.max(np.abs(clone.transfer[lvl]["y"] - tr["y"])))
            tf = max(tf, e)
            if e > t["transfer_fs"]:
                fail_tf.append((50.0, lvl))
    rows.append(_check("transfer_curve_fs", tf, t["transfer_fs"], not fail_tf, applicable=nonlinear,
                       failing=fail_tf))

    if aliasing_mode == "authentic":
        rows.append(_alias_match(target, clone, t))
    else:
        rows.append(_added_alias(target, clone, t, family))
    rows.append(_dynamics(target, clone, profile, t))
    return rows


def _alias_match(target, clone, t) -> dict:
    """Authentic clones: folded products within aliasing_match_db of the
    target's wherever either is above the floor."""
    floor, allow = t["aliasing_floor_dbc"], t["aliasing_match_db"]
    worst, fail = 0.0, []
    for key, tr in target.tones.items():
        cr = clone.tones.get(key)
        if cr is None:
            continue
        a, b = max(tr["fold_db"], floor), max(cr["fold_db"], floor)
        if a <= floor and b <= floor:
            continue
        worst = max(worst, abs(a - b))
        if abs(a - b) > allow:
            fail.append(key)
    return _check("aliasing_match_db", worst, allow, not fail, failing=fail,
                  note="authentic clone: alias products matched to the target's above "
                       f"{floor:.0f} dBc")


def _added_alias(target, clone, t, family) -> dict:
    """Enhanced clones: added aliasing; under-reproduction is a limitation only."""
    allow = t["aliasing_db"][family]
    added = 0.0
    fail_alias, under = [], []
    for key, tr in target.tones.items():
        cr = clone.tones.get(key)
        if cr is None:
            continue
        if cr["fold_db"] < t["aliasing_floor_dbc"]:
            if tr["fold_db"] > t["aliasing_floor_dbc"]:
                under.append(key)
            continue
        excess = cr["fold_db"] - max(tr["fold_db"], t["aliasing_floor_dbc"])
        added = max(added, excess)
        if excess > allow:
            fail_alias.append(key)
        elif tr["fold_db"] - cr["fold_db"] > allow:
            under.append(key)
    return _check("added_aliasing_db", added, allow, not fail_alias, failing=fail_alias,
                  note=(f"target aliasing under-reproduced {summarise_range(under)} (limitation)"
                        if under else ""))


def _dynamics(target, clone, profile, t) -> dict:
    dyn_applicable = profile.get("memory") == "long"
    tau_err = gain_err = 0.0
    fail_dyn = []
    if dyn_applicable:
        for name, td in target.dynamics.items():
            cd = clone.dynamics.get(name)
            if not cd:
                continue
            for edge in ("up", "down"):
                te, ce = td[edge], cd[edge]
                gain_err = max(gain_err, abs(ce["change_db"] - te["change_db"]))
                if abs(te["change_db"]) > 0.5 and te["tau_s"] > 0:
                    rel = abs(ce["tau_s"] - te["tau_s"]) / te["tau_s"]
                    tau_err = max(tau_err, rel)
                    if rel > t["dynamics_tau_rel"]:
                        fail_dyn.append(f"{name} {edge}")
                if abs(ce["change_db"] - te["change_db"]) > t["dynamics_gain_db"]:
                    fail_dyn.append(f"{name} {edge} gain")
    return _check("dynamics_timing_rel", tau_err, t["dynamics_tau_rel"], not fail_dyn,
                  applicable=dyn_applicable, note=f"gain change error {gain_err:.3f} dB",
                  failing=", ".join(sorted(set(fail_dyn))))
