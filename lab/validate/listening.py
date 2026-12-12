"""Blind listening records: the evidence a transparent grade needs.

A record holds the results of a blind ABX test of one clone against its
target (tools/abx.py builds the test page): for each clip, how many trials
were run and how many the listener got right. Records live under the data
root at listening/<model id>.json, never in the repository.

The clone counts as not told apart, and may be graded transparent, only
when every clip has at least MIN_TRIALS trials, there are at least
MIN_CLIPS clips, and no clip's score is better than chance at the
SIGNIFICANCE level (one-sided binomial test). A clip the listener told
apart blocks the grade, however the others went.
"""
from __future__ import annotations

import json
import math

from .. import records

MIN_TRIALS = 16
MIN_CLIPS = 3
SIGNIFICANCE = 0.05


def p_value(trials: int, correct: int) -> float:
    """Chance of at least `correct` right answers out of `trials` by guessing."""
    return sum(math.comb(trials, k) for k in range(correct, trials + 1)) / 2 ** trials


def judge(clips: list[dict]) -> dict:
    """The verdict on a list of {"name", "trials", "correct"} results."""
    rows, reasons = [], []
    for c in clips:
        n, k = int(c["trials"]), int(c["correct"])
        if not 0 <= k <= n:
            raise ValueError(f"clip {c.get('name')}: {k} correct out of {n} trials")
        p = p_value(n, k)
        told = p < SIGNIFICANCE
        rows.append({"name": str(c.get("name", "")), "trials": n, "correct": k, "p_value": round(p, 5),
                     "told_apart": told})
        if told:
            reasons.append(f"{c.get('name')}: told apart ({k} of {n}, p = {p:.3f})")
        elif n < MIN_TRIALS:
            reasons.append(f"{c.get('name')}: only {n} trials (at least {MIN_TRIALS} needed)")
    if len(rows) < MIN_CLIPS:
        reasons.append(f"{len(rows)} clips (at least {MIN_CLIPS} needed)")
    return {"clips": rows, "transparent": not reasons, "reasons": reasons}


def _path(model_id: str):
    return records.data_root() / "listening" / f"{model_id}.json"


def save(model_id: str, clips: list[dict], note: str = "") -> dict:
    rec = {"model_id": model_id, "created_utc": records.utc_now(), "note": note, **judge(clips)}
    p = _path(model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def load(model_id: str) -> dict | None:
    """The model's listening verdict, judged again from its clips, or None."""
    try:
        rec = json.loads(_path(model_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"model_id": model_id, "created_utc": rec.get("created_utc"), **judge(rec.get("clips", []))}
