#!/usr/bin/env python3
"""Run a sweep of catalogued plugins, one end-to-end run per label.

    python3 tools/sweep.py PLAN [--budget 3600] [--retry-failed] [--only P003-a ...]

PLAN is a text file with one catalogue label per line (P001-a, P001-b, ...;
blank lines and lines starting with # are ignored). Each label is run as
`plugprint run plugin:LABEL --budget BUDGET` in its own process: capture,
fit and the sealed exam. The sweep resumes where it stopped: a label with a
report is never run again, and a label that failed is run again only with
--retry-failed. A plugin that crashes, hangs or refuses to load ends its own
run, which is recorded, and the sweep moves on.

State is kept in the data root under sweep/state.json (labels, outcomes,
report ids, times). Each run's console output goes to private/sweep-logs/,
since a plugin may print its own name there.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lab import catalogue, records  # noqa: E402

CAPTURE_ALLOWANCE_S = 3 * 3600.0      # measure and dataset renders, on top of the fit budget
EXAM_ALLOWANCE_S = 1800.0
_REPORT = re.compile(r"^report (rep_[0-9A-Za-z]+)", re.M)
_OUTCOME = re.compile(r"^(P\d{3}-[a-z]): ([A-Z_]+)", re.M)


def read_plan(path: Path) -> list[str]:
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if not catalogue.is_label(line):
            raise SystemExit(f"{line!r} is not a catalogue label such as P001-b")
        catalogue.resolve(line)      # refuses labels the catalogue lacks
        if line in labels:
            raise SystemExit(f"{line} is listed twice")
        labels.append(line)
    return labels


def state_path() -> Path:
    return records.data_root() / "sweep" / "state.json"


def load_state() -> dict:
    p = state_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"runs": {}}


def save_state(state: dict) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def run_one(label: str, budget_s: float, extra: list[str], command: list[str] | None = None) -> dict:
    """One end-to-end run in its own process; returns its state entry."""
    logs = records.data_root() / "private" / "sweep-logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{label}.log"
    cmd = command or [sys.executable, "-m", "lab.cli", "run", f"plugin:{label}", "--budget", str(budget_s), *extra]
    limit = budget_s + CAPTURE_ALLOWANCE_S + EXAM_ALLOWANCE_S
    t0 = time.time()
    entry = {"started_utc": records.utc_now(), "budget_s": budget_s}
    with open(log, "w", encoding="utf-8") as fh:
        try:
            proc = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=fh, text=True, timeout=limit)
            out, code = proc.stdout, proc.returncode
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            code = None
        fh.write("\n--- stdout ---\n" + out)
    entry["seconds"] = round(time.time() - t0, 1)
    rep = _REPORT.search(out)
    if code is None:
        entry.update(status="timed_out", reason=f"no result within {limit / 3600:.1f} h")
    elif code == 0 and rep:
        entry.update(status="done", report=rep.group(1))
        m = _OUTCOME.search(out)
        if m:
            entry["outcome"] = m.group(2).lower()
    else:
        entry.update(status="failed", returncode=code, reason=_reason(log))
    return entry


def _reason(log: Path) -> str:
    """The last line of the run's error output, with anything that looks like
    a path or a quoted name taken out (the state file is not private)."""
    lines = [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").split("--- stdout ---")[0]
             .splitlines() if ln.strip()]
    last = lines[-1] if lines else "no error output"
    last = re.sub(r"(/[^\s'\"]+)+", "<path>", last)
    last = re.sub(r"'[^']*'|\"[^\"]*\"", "<name>", last)
    return last[:200]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--budget", type=float, default=3600.0, help="fit budget per run, in seconds")
    ap.add_argument("--preset", choices=["full", "quick"], default="full")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, metavar="LABEL")
    ap.add_argument("--again", action="store_true",
                    help="run the chosen labels even if they already have a report (use with --only)")
    ap.add_argument("--dry-run", action="store_true", help="list what would run")
    ap.add_argument("--without-neural", action="store_true",
                    help="run even though the recurrent model family is not installed")
    args = ap.parse_args(argv)
    from lab.fit import recurrent
    if not (recurrent.available() or args.without_neural or args.dry_run):
        raise SystemExit("the recurrent model family is not installed (pip install -e '.[neural]'), so "
                         "dynamic targets would stop after the level-dependent rounds; install it or pass "
                         "--without-neural")

    labels = read_plan(args.plan)
    if args.only:
        labels = [lb for lb in labels if lb in set(args.only)]
    state = load_state()
    todo = []
    for lb in labels:
        st = state["runs"].get(lb, {}).get("status")
        if args.again and args.only:
            pass
        elif st == "done" or (st and not args.retry_failed):
            continue
        todo.append(lb)
    print(f"sweep: {len(labels)} labels, {len(labels) - len(todo)} already run, {len(todo)} to run", flush=True)
    if args.dry_run:
        print("\n".join(todo))
        return 0
    for i, lb in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {lb} ({catalogue.category(lb)}) started {time.strftime('%H:%M')}", flush=True)
        entry = run_one(lb, args.budget, ["--preset", args.preset])
        state = load_state()
        state["runs"][lb] = entry
        save_state(state)
        what = entry.get("outcome") or entry.get("reason", "")
        print(f"    {entry['status']}: {what} ({entry['seconds'] / 60:.0f} min)", flush=True)
    problems = catalogue.check()
    print("catalogue check: " + ("ok" if not problems else "; ".join(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
