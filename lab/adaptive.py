"""Adaptive experiments: when a clone misses, design test signals aimed at
the miss, render them through the target, add them to training only, and fit
again.

Each failing check row names the conditions it failed at, and the dev
split's worst segments name the material the model handles worst. Both map
to probes:

    transfer curve, harmonics, THD  -> dense level ladders of steady tones
    even-order harmonics or DC      -> asymmetric tones at those levels
    frequency response below 200 Hz -> long low tones
    dynamics                        -> loud-to-quiet steps
    intermodulation                 -> two-tone sets
    aliasing (authentic or added)   -> steady tones at the failing
                                       frequencies and levels
    worst dev segments              -> more of that material, new seeds

Adaptive experiments never see the final exam. Misses are read from a
diagnostic report (lab.diagnose): ESR on the diagnostic split and the clone
measured on a tone grid offset from the exam's. Rounds are compared, the run
stops and the next round starts from the best model by that report alone.
The test split never changes, and the exam (lab.validate.run) runs once,
after the run has chosen and frozen its model; this module may not import
it (tools/check_boundaries.py).

Every probe is recorded with its generator, arguments, seed, round and the
row it aims at. A run makes at most MAX_ROUNDS probe rounds and renders at
most EXTRA_SHARE of the original dataset's length in probes.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import records
from .capture import Capture
from .dataset import SPLIT_SEED_BASE, DatasetView, Integrity, _segment
from .render import RenderBackend, render
from .signals import generate
from .signals.generators import Signal

MAX_ROUNDS = 3
EXTRA_SHARE = 0.2
#: probes rendered twice per round, for a measured repeat null
REPEAT_PROBES = 2
#: a probe round is not started with less compute budget than this for its fit
MIN_ROUND_S = 60.0
PROBE_SEED_BASE = 41_000
PROBE_S = 2.0
WARMUP_S = 1.0
OUTCOME_RANK = {"pass": 0, "pass_with_limits": 1, "partially_modelled": 2, "fail": 3, "budget_exhausted": 3,
                "inconclusive": 3, "unmodellable": 4}


def dataset_seconds(capture: Capture) -> float:
    return sum(float(it["seconds"]) for split in capture.record["splits"].values() for it in split)


def probe_seconds(capture: Capture) -> float:
    return sum(float(p["seconds"]) for p in capture.record.get("probes", []))


def _levels(conds, lo=-48.0, hi=6.0):
    lv = sorted({c[1] for c in conds if c[1] is not None})
    if not lv:
        return []
    a, b = max(lo, lv[0] - 3.0), min(hi, lv[-1] + 3.0)
    return [float(v) for v in np.round(np.arange(a, b + 0.01, 1.0), 1)]


def _freqs(conds, count=3):
    fs = sorted({c[0] for c in conds if c[0]})
    if not fs:
        return [1000.0]
    idx = np.unique(np.linspace(0, len(fs) - 1, min(count, len(fs))).round().astype(int))
    return [float(fs[i]) for i in idx]


def design(report: dict, worst_dev: list[str], round_no: int, seconds: float, headroom: bool) -> list[tuple]:
    """Probe signals for one round: (Signal, reason) pairs within `seconds`."""
    top = 6.0 if headroom else 0.0
    rows = {r["name"]: r for r in report["checks"] if r.get("applicable", True) and not r["passed"]}
    seed = PROBE_SEED_BASE + 100 * round_no
    out = []

    def add(gen, args, reason, row, seeded=False):
        nonlocal seed
        seed += 1
        sid = f"probe{round_no}_{len(out):03d}_{gen}"
        sig = generate(sid, gen, args, seed if seeded else None, "train")
        out.append((sig, {"round": round_no, "reason": reason, "row": row}))

    n = int(PROBE_S * 48000)
    for name in ("transfer_curve_fs", "harmonics_db", "thd_db"):
        r = rows.get(name)
        if r and r.get("conditions"):
            freqs = _freqs(r["conditions"]) if name != "transfer_curve_fs" else [50.0, 200.0, 1000.0]
            levels = [l for l in _levels(r["conditions"], hi=top)]
            for f in freqs:
                add("level_steps", {"freq": f, "levels_dbfs": levels, "segment_s": 0.1},
                    f"{name} misses {r.get('failing', '')}: steady tones in 1 dB steps", name)
    for name in ("dc_offset_fs",):
        r = rows.get(name)
        if r and r.get("conditions"):
            for f in _freqs(r["conditions"], 2):
                for lvl in sorted({c[1] for c in r["conditions"]})[-3:]:
                    add("asym_tone", {"freq": f, "samples": n // 2, "peak_dbfs": min(lvl, top), "second": 0.5},
                        f"{name} misses {r.get('failing', '')}: asymmetric tone", name)
    if "harmonics_db" in rows and rows["harmonics_db"].get("conditions"):
        r = rows["harmonics_db"]
        for f in _freqs(r["conditions"], 2):
            for lvl in sorted({c[1] for c in r["conditions"]})[-2:]:
                for ph in (0.0, math.pi / 2):
                    add("asym_tone", {"freq": f, "samples": n // 2, "peak_dbfs": min(lvl, top), "second": 0.5,
                                      "phase": ph}, f"harmonics_db misses {r.get('failing', '')}: asymmetric tone",
                        "harmonics_db")
    for name in ("magnitude_error_db", "phase_error_deg"):
        r = rows.get(name)
        if r and r.get("conditions"):
            low = [c for c in r["conditions"] if c[0] and c[0] < 200.0]
            for f in _freqs(low, 3) if low else []:
                for lvl in (-30.0, -18.0, -6.0):
                    add("sine", {"freq": f, "samples": 2 * n, "peak_dbfs": lvl},
                        f"{name} misses {r.get('failing', '')}: long low tone", name)
    r = rows.get("dynamics_timing_rel")
    if r:
        for loud in (-6.0, 0.0, top):
            for quiet in (-40.0, -24.0):
                add("level_steps", {"freq": 1000.0, "levels_dbfs": [quiet, loud, quiet, loud, quiet],
                                    "segment_s": 0.4}, f"dynamics misses {r.get('failing', '')}: loud-to-quiet steps",
                    "dynamics_timing_rel")
    r = rows.get("intermodulation_db")
    if r and r.get("conditions"):
        for lvl in sorted({c[1] for c in r["conditions"]}):
            for f1, f2, ratio in ((60.0, 7000.0, 4.0), (19000.0, 20000.0, 1.0), (200.0, 3000.0, 2.0)):
                add("two_tone", {"f1": f1, "f2": f2, "samples": n // 2, "peak_dbfs": min(lvl, top), "ratio": ratio},
                    f"intermodulation misses {r.get('failing', '')}: two-tone set", "intermodulation_db")
    for name in ("aliasing_match_db", "added_aliasing_db"):
        r = rows.get(name)
        if r and r.get("conditions"):
            for f in _freqs(r["conditions"], 3):
                lv = sorted({c[1] for c in r["conditions"] if c[0] == f})
                levels = [float(l) for l in np.round(np.arange(lv[0] - 2.0, lv[-1] + 2.01, 1.0), 1) if l <= top]
                if levels:
                    add("level_steps", {"freq": f, "levels_dbfs": levels, "segment_s": 0.25},
                        f"{name} misses {r.get('failing', '')}: steady tones at that frequency", name)
    for k, sid in enumerate(worst_dev):
        family = sid.split("_", 2)[2]
        for t in (0.0, top):
            sig = _segment(family, PROBE_S, PROBE_SEED_BASE + 1000 * round_no + 10 * k + int(t), "train",
                           900 + 10 * round_no + k, t)
            sig.id = f"probe{round_no}_{len(out):03d}_{family}"
            out.append((sig, {"round": round_no, "reason": f"dev segment {sid} fits worst: more {family}",
                              "row": "dev_esr"}))
    # Keep within the time allowance, alternating between the kinds of probe
    # so one failing row cannot use it all.
    by_row: dict = {}
    for sig, why in out:
        by_row.setdefault(why["row"], []).append((sig, why))
    picked, used = [], 0.0
    while any(by_row.values()):
        for row in list(by_row):
            if not by_row[row]:
                continue
            sig, why = by_row[row].pop(0)
            dur = len(sig.samples) / 48000 + WARMUP_S
            if used + dur <= seconds:
                picked.append((sig, why))
                used += dur
    return picked


def worst_dev_segments(capture: Capture, model, count: int = 3) -> list[str]:
    view = DatasetView(capture.record["splits"], "fit")
    scores = []
    lat = model.latency
    for item, (x, y, warm) in zip(capture.record["splits"]["dev"], view.pairs("dev")):
        p = model.process(x)
        if lat:
            p = p[lat:]
            y = y[:len(p)]
        a, b = y[warm:], p[warm:len(y)]
        d = float(np.sum(a ** 2))
        scores.append((float(np.sum((a - b) ** 2)) / d if d else 0.0, item["signal_id"]))
    scores.sort(reverse=True)
    return [sid for _, sid in scores[:count]]


def add_probes(capture: Capture, backend: RenderBackend, probes: list[tuple], progress=None) -> Capture:
    """A new capture: the same measurement, dev and test splits, and the
    training split plus the rendered probes."""
    say = progress or (lambda m: None)
    rec = capture.record
    fs = rec["render"]["sample_rate_hz"]
    align = int(rec["render"]["alignment_samples"])
    nw = int(WARMUP_S * fs)
    items, sigs, log = [], [], []
    integ = Integrity()
    for sig, why in probes:
        say(f"probe {sig.id}: {why['reason']}")
        warm = generate(f"{sig.id}_warm", "pink_noise", {"seconds": WARMUP_S, "peak_dbfs": -18.0},
                        seed=SPLIT_SEED_BASE["train"] + 500, split="train").samples
        x = np.concatenate([warm, sig.samples]).astype(np.float32)
        res = render(backend, x, sample_rate=fs, block_size=rec["render"]["block_size"], tail=align)
        integ.add(res)
        if not res.ok:
            # A broken render is recorded and left out of training.
            say(f"probe {sig.id} dropped: {res.non_finite} non-finite samples, truncated {res.truncated}")
            integ.dropped.append(sig.id)
            continue
        y = res.output[align:]
        if len(items) < REPEAT_PROBES:
            again = render(backend, x, sample_rate=fs, block_size=rec["render"]["block_size"], tail=align)
            integ.add(again)
            integ.repeat(y, again.output[align:])
        in_sha, out_sha = records.put_audio(x, fs), records.put_audio(y, fs)
        items.append({"signal_id": sig.id, "input": f"blobs/{in_sha[:2]}/{in_sha}.wav",
                      "output": f"blobs/{out_sha[:2]}/{out_sha}.wav", "seconds": len(x) / fs, "warmup": nw})
        sigs.append(sig.record(in_sha, out_sha))
        log.append({"signal_id": sig.id, "seconds": len(x) / fs, **why})
    exp = {
        "schema": "plugprint.experiment/1", "id": records.new_id("exp"), "created_utc": records.utc_now(),
        "code_version": records.code_version(), "target": rec["target"], "purpose": "adaptive_probes",
        "render": {**rec["render"]},
        "state": {"initial": "warmed", "reset_procedure": "new_instance", "warmup_seconds": WARMUP_S,
                  "preconditioning_signal": "pink_noise_-18"},
        "signals": sigs,
        "integrity": integ.record(rec["profile"]["repeatability_floor_db"]),
    }
    records.write_record(exp)
    splits = {k: list(v) for k, v in rec["splits"].items()}
    splits["train"] = splits["train"] + items
    new = {**rec, "id": records.new_id("cap"), "created_utc": records.utc_now(),
           "code_version": records.code_version(), "experiments": rec["experiments"] + [exp["id"]],
           "splits": splits, "parent_capture": rec.get("parent_capture", rec["id"]),
           "probes": rec.get("probes", []) + log}
    if new["splits"]["test"] != rec["splits"]["test"]:
        raise RuntimeError("the test split must not change")
    records.write_record(new)
    return Capture(new, capture.measurement)


def better(a: dict, b: dict) -> bool:
    """True when diagnostic report a is better than diagnostic report b:
    a better verdict on the diagnostic rows, then a lower diagnostic ESR.
    Exam reports carry no diagnostic ESR and are refused."""
    for r in (a, b):
        if "diag_esr" not in r.get("metrics", {}):
            raise ValueError(f"report {r.get('id')} is not a diagnostic report")
    ra, rb = OUTCOME_RANK.get(a["verdict"]["outcome"], 5), OUTCOME_RANK.get(b["verdict"]["outcome"], 5)
    if ra != rb:
        return ra < rb
    return a["metrics"]["diag_esr"] < b["metrics"]["diag_esr"]


def _entry(k: int, fitted, report: dict, probes: int | None = None) -> dict:
    e = {"round": k, "capture_id": fitted.capture.record["id"], "model_id": report["model_id"],
         "outcome": report["verdict"]["outcome"], "diag_esr": report["metrics"]["diag_esr"]}
    if probes is not None:
        e["probes"] = probes
    return e


def run_adaptive(first, report: dict, backend: RenderBackend, fit, diagnose, budget_s: float,
                 progress=None, rounds: int = MAX_ROUNDS) -> tuple:
    """Probe rounds after a first fit whose diagnostic report is not a pass.

    `first` is the fitted clone (with .capture, .model and .manifest),
    `report` its diagnostic report. `fit(capture, seconds, start)` continues
    from model `start` on a capture within a budget and returns a fitted
    clone; `diagnose(fitted)` returns its diagnostic report. Returns the best
    fitted clone and the round history, both chosen by diagnostics only."""
    import time
    say = progress or (lambda m: None)
    t0 = time.monotonic()
    capture = first.capture
    allowance = EXTRA_SHARE * dataset_seconds(capture)
    best, best_rep = first, report
    history = [_entry(0, first, report)]
    current, cur_report = first, report
    for k in range(1, rounds + 1):
        if best_rep["verdict"]["outcome"] == "pass":
            break
        left = allowance - probe_seconds(current.capture)
        if left < PROBE_S + WARMUP_S:
            say("adaptive: probe allowance used")
            break
        remaining = budget_s - (time.monotonic() - t0)
        if remaining / (rounds - k + 1) < MIN_ROUND_S:
            say("adaptive: compute budget used")
            break
        per_round = left / (rounds - k + 1)
        worst = worst_dev_segments(current.capture, best.model)
        probes = design(cur_report, worst, k, per_round,
                        current.capture.record["profile"].get("headroom_ok", False))
        if not probes:
            say("adaptive: nothing to aim at")
            break
        say(f"adaptive round {k}: {len(probes)} probes, "
            f"{sum(len(s.samples) for s, _ in probes) / 48000:.1f} s")
        cap = add_probes(current.capture, backend, probes, progress)
        remaining = budget_s - (time.monotonic() - t0)
        # The round's fit gets its share of what is left after the probes
        # were rendered, never more than is left.
        current = fit(cap, max(0.0, remaining) / (rounds - k + 1), best.model)
        cur_report = diagnose(current)
        history.append(_entry(k, current, cur_report, len(probes)))
        say(f"adaptive round {k}: {cur_report['verdict']['outcome']} on diagnostics, "
            f"diagnostic ESR {cur_report['metrics']['diag_esr']:.3e}")
        if better(cur_report, best_rep):
            best, best_rep = current, cur_report
    return best, history
