"""Fit one knob-conditioned recurrent model on a settings grid.

The model hears every fit setting at once, with the knob's value as an
input, and is picked on the fit settings' dev splits. Held-out settings are
never opened here: the data comes through a grid fit view, which refuses
them, and only fit settings' captures are read for anything else.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from .. import grid as grids
from ..capture import load_capture
from ..models.recurrent import knob_scale
from . import recurrent as rec
from .data import dev_esr
from .refine import MARGIN, makes_dc
from ..validate.thresholds import CLONE

#: Share of the budget the first round gets; the second continues from it.
FIRST_SHARE = 0.5
MIN_ROUND_S = 30.0


@dataclass
class GridFit:
    model: object
    manifest: dict
    dev_esr: float
    dev_by_setting: dict = field(default_factory=dict)
    history: list[float] = field(default_factory=list)
    seconds: float = 0.0


def schedule(quick: bool) -> list:
    """(config, continue from the best so far) per round."""
    if quick:
        return [(rec.RNNConfig(hidden=8, steps=40, lr=3e-3, seed=1, seq=1024, warm=256, batch=8), False),
                (rec.RNNConfig(hidden=8, steps=40, lr=1e-3, seed=2, seq=1024, warm=256, batch=8), True)]
    return [(rec.RNNConfig(hidden=24, steps=100000, lr=2e-3, seed=1), False),
            (rec.RNNConfig(hidden=24, steps=100000, lr=7e-4, seed=2), True)]


def knob_of(pid: str, knob: str, pts, form: str = "inputs") -> dict:
    values = [p.value for p in pts]
    return {"pid": pid, "name": knob, "low": float(min(values)), "high": float(max(values)),
            "value": float(min(values)), "form": form}


def fit_grid(pid: str, knob: str, budget_s: float = 3600.0, quick: bool = False, progress=None,
             pts=None, form: str = "inputs", leave_out: list[str] | None = None,
             repeat_from: float | None = None, repeat: int = 1, init_model: str | None = None,
             window_s: float | None = None, pre_emphasis: float = 0.0) -> GridFit:
    """`form`: how the model takes the knob (see RecurrentModel). With
    `leave_out`, those fit settings are not trained on but still scored on
    their dev splits: a check of how the model handles settings it never
    heard that touches no held-out setting and no test split. Such a
    package cannot be examined. With `repeat_from`, settings at or above that
    knob value are drawn `repeat` times as often in training (where the
    error is largest). With `init_model`, training continues from an earlier
    package of the same grid. `window_s` sets the length of each scored
    training window (default about 85 ms): a release that takes longer than
    the window is never seen whole, so a slow compressor needs longer ones.
    The batch shrinks to keep the samples per step about the same.
    `pre_emphasis` weights the treble in half the training loss (see
    RNNConfig); the dev splits still pick on plain ESR."""
    from ..package import save_package

    say = progress or (lambda m: None)
    if not rec.available():
        raise RuntimeError("grid fits need the recurrent model's training framework (install .[neural])")
    pts = grids.points(pid, knob) if pts is None else pts
    view = grids.GridView(pts, "fit")
    fit_pts = view.settings()
    # Only the fit settings' records are read, even for this check: the
    # exam checks that the held-out ones share the signals too.
    problems = grids.check_shared(fit_pts)
    if problems:
        raise grids.GridError("; ".join(problems))
    info = knob_of(pid, knob, pts, form)
    scale = lambda v: knob_scale(v, info["low"], info["high"])
    leave_out = list(leave_out or [])
    unknown = set(leave_out) - {p.label for p in fit_pts}
    if unknown:
        raise grids.GridError(f"only fit settings can be left out: {', '.join(sorted(unknown))}")
    if len(fit_pts) - len(leave_out) < 2:
        raise grids.GridError("leave at least two fit settings to train on")

    train = [(x, y, w, scale(p.value)) for p in fit_pts if p.label not in leave_out
             for x, y, w, _ in view.pairs("train", p.label)
             for _ in range(max(1, int(repeat)) if repeat_from is not None and p.value >= repeat_from else 1)]
    start = None
    if init_model:
        from ..package import load_package
        man0, start = load_package(init_model)
        g0 = (man0.get("config") or {}).get("grid") or {}
        if g0.get("pid") != pid or g0.get("knob") != knob or getattr(start, "knob", None) is None:
            raise grids.GridError(f"{init_model} is not a model of the {pid} {knob} grid")
        if (start.knob.get("form", "inputs"), start.knob["low"], start.knob["high"]) != (form, info["low"], info["high"]):
            raise grids.GridError(f"{init_model} takes the knob differently (form or range)")
        held = {p.label for p in pts if p.role == "held_out"}
        if held & {f["label"] for f in g0.get("fit", [])}:
            raise grids.GridError(f"{init_model} was fitted on a setting that is now held out")
    dev = {p.label: (p.value, [(x, y, w) for x, y, w, _ in view.pairs("dev", p.label)]) for p in fit_pts}
    caps = {p.label: load_capture(p.capture_id) for p in fit_pts}
    first = caps[fit_pts[0].label]
    fs = int(first.record["render"]["sample_rate_hz"])
    keep_dc = any(makes_dc(c.measurement) for c in caps.values())
    say(f"grid fit: {len(fit_pts)} fit settings ({', '.join(p.label for p in fit_pts)}), "
        f"{len(train)} training segments; held out: "
        + ", ".join(p.label for p in pts if p.role == "held_out")
        + (f"; left out of training, scored on dev: {', '.join(leave_out)}" if leave_out else "")
        + f"; knob form {form}")

    def score(model):
        by = {}
        for label, (value, pairs) in dev.items():
            model.set_knob(value)
            by[label] = dev_esr(model, pairs)
        model.set_knob(info["low"])
        # Picked on the settings it trained on: a left-out one only reports.
        picked = [v for k, v in by.items() if k not in leave_out]
        return sum(picked) / len(picked), by

    t0 = time.monotonic()
    best, history = None, []
    rounds = schedule(quick)
    for i, (cfg, warm) in enumerate(rounds):
        left = budget_s - (time.monotonic() - t0)
        if left < MIN_ROUND_S and best is not None:
            break
        limit = left * (FIRST_SHARE if i == 0 and len(rounds) > 1 else 0.95)
        if keep_dc:
            cfg = replace(cfg, dc_block_hz=0.0)
        if pre_emphasis:
            cfg = replace(cfg, pre_emphasis=pre_emphasis)
        if window_s:
            seq = max(256, int(window_s * fs))
            cfg = replace(cfg, seq=seq, warm=max(cfg.warm, seq // 4),
                          batch=max(2, round(cfg.batch * (cfg.seq + cfg.warm) / (seq + max(cfg.warm, seq // 4)))))
        init = best[1] if warm and best is not None else start
        model = rec.fit_recurrent(train, fs, replace(cfg, time_limit_s=max(1.0, limit)), init=init,
                                  progress=say, knob=info)
        mean, by = score(model)
        history.append(mean)
        say(f"grid round {i}: mean dev ESR {mean:.3e} ("
            + ", ".join(f"{k} {v:.2e}" for k, v in by.items()) + ")")
        if best is None or mean < best[0]:
            best = (mean, model, by)
    seconds = time.monotonic() - t0
    model = best[1]
    grid_info = {"pid": pid, "knob": knob, "form": form,
                 "fit": [{"label": p.label, "value": p.value, "capture_id": caps[p.label].record.get(
                     "parent_capture", p.capture_id)} for p in fit_pts if p.label not in leave_out],
                 "left_out": leave_out, "repeat_from": repeat_from, "repeat": int(repeat),
                 "init_model": init_model, "window_s": window_s, "pre_emphasis": pre_emphasis,
                 "held_out": [p.label for p in pts if p.role == "held_out"]}
    fit_info = {"dev_esr_history": history, "dev_esr_by_setting": best[2], "stop_reason": "budget",
                "budget_exhausted": best[0] > MARGIN * CLONE["esr"]["nonlinear"], "stalled": False, "seconds": round(seconds, 1)}
    manifest = save_package(model, capture=first.record, config_extra={"grid": grid_info, "fit": fit_info})
    say(f"grid fit: package {manifest['id']}, mean dev ESR {best[0]:.3e} in {seconds:.0f} s")
    return GridFit(model, manifest, best[0], best[2], history, seconds)
