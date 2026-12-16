"""The sweep report: what each catalogued run reached and why it fell short.

Each run gets failure tags drawn from its report (failing check rows and an
unmodellable property), its capture's render-consistency rows and the
sweep's own record (host failures, timeouts). Two outputs are written:

- `sweep/summary.md`: labels, categories, verdicts, grades and tags only. It
  holds no plugin name and can be copied into the repository.
- `private/sweep-report.md`: the same with the plugins' names, for the owner.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import catalogue, records

# Substrings of failing check-row names and the tag each one gives.
_ROW_TAGS = [("aliasing", "aliasing"), ("harmonic", "harmonics"), ("thd", "harmonics"),
             ("intermod", "imd"), ("imd", "imd"), ("dynamics", "dynamics"), ("transfer", "transfer curve"),
             ("magnitude", "linear response"), ("phase", "linear response"), ("esr", "overall error"),
             ("stability", "stability"), ("dc_", "dc offset")]
_PROPERTY_TAGS = {"stochastic": "noise", "time_varying": "modulation", "long_memory": "long memory",
                  "block_size_dependent": "block dependent"}
_CONSISTENCY_TAGS = {"mode_realtime": "mode dependent", "block_small": "block dependent",
                     "block_large": "block dependent"}
_STATUS_TAGS = {"failed": "host failure", "timed_out": "timed out"}


def tags_for(entry: dict, report: dict | None, capture: dict | None) -> list[str]:
    tags: list[str] = []

    def add(t: str) -> None:
        if t not in tags:
            tags.append(t)

    if entry.get("status") in _STATUS_TAGS:
        add(_STATUS_TAGS[entry["status"]])
    if report:
        v = report["verdict"]
        if v.get("failing_property") in _PROPERTY_TAGS:
            add(_PROPERTY_TAGS[v["failing_property"]])
        if v["outcome"] == "budget_exhausted":
            add("budget")
        for r in report.get("checks", []):
            if r.get("applicable", True) and not r.get("passed", True):
                name = r["name"]
                hit = next((t for key, t in _ROW_TAGS if key in name), None)
                add(hit or name)
    if capture:
        for r in capture.get("consistency", {}).get("rows", []):
            if r.get("applicable") and not r.get("passed", True):
                add(_CONSISTENCY_TAGS[r["name"]])
    return tags


def _read(kind: str, rid: str | None) -> dict | None:
    if not rid:
        return None
    try:
        return records.read_record(kind, rid)
    except Exception:
        return None


def rows() -> list[dict]:
    state_file = records.data_root() / "sweep" / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {"runs": {}}
    out = []
    for label, entry in sorted(state["runs"].items()):
        rep = _read("reports", entry.get("report"))
        cap = _read("captures", rep["capture_id"]) if rep else None
        g = (rep or {}).get("metrics", {}).get("grade") or {}
        out.append({
            "label": label, "category": catalogue.category(label) or "?",
            "status": entry.get("status"),
            "outcome": rep["verdict"]["outcome"] if rep else entry.get("status"),
            "grade": g.get("name"), "relative": g.get("relative"),
            "test_esr": (rep or {}).get("metrics", {}).get("test_esr"),
            "minutes": round(entry.get("seconds", 0) / 60),
            "report": entry.get("report"),
            "tags": tags_for(entry, rep, cap),
        })
    return out


def _table(rs: list[dict], names: dict | None) -> list[str]:
    head = ["label", *(["plugin"] if names else []), "category", "verdict", "grade", "relative", "test ESR",
            "min", "tags"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rs:
        esr = "" if r["test_esr"] is None else f"{r['test_esr']:.2g}"
        cells = [r["label"], *([names.get(r["label"].split("-")[0], "?")] if names else []), r["category"],
                 (r["outcome"] or "").replace("_", " "), r["grade"] or "none", r["relative"] or "none", esr,
                 str(r["minutes"]), ", ".join(r["tags"]) or "none"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write() -> tuple[Path, Path]:
    rs = rows()
    counts = Counter(t for r in rs for t in r["tags"])
    outcomes = Counter(r["outcome"] for r in rs)
    body = [f"Runs: {len(rs)}. " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in outcomes.most_common()) + ".",
            ""]
    tag_lines = ["| tag | runs |", "|---|---|", *(f"| {t} | {n} |" for t, n in counts.most_common())]
    cat = catalogue.load()["entries"]
    names = {pid: e["names"][0] if e["names"] else "?" for pid, e in cat.items()}
    root = records.data_root()
    public = root / "sweep" / "summary.md"
    private = root / "private" / "sweep-report.md"
    public.parent.mkdir(parents=True, exist_ok=True)
    private.parent.mkdir(parents=True, exist_ok=True)
    public.write_text("\n".join(["# Sweep summary", "", *body, *_table(rs, None), "", "## Failure tags", "",
                                 *tag_lines, ""]), encoding="utf-8")
    private.write_text("\n".join(["# Sweep report (private)", "", *body, *_table(rs, names), "",
                                  "## Failure tags", "", *tag_lines, ""]), encoding="utf-8")
    return public, private
