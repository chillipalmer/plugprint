#!/usr/bin/env python3
"""The benchmark gate: every benchmark at one preset, checked against the
registry's accepted verdicts.

Resumable at two levels: a benchmark already in the summary is skipped, and
a benchmark stopped part way resumes its own capture and fit from their
checkpoints. Run it again after a restart with the same arguments.

  python3 tools/gate.py                    # full preset, every benchmark
  python3 tools/gate.py --only B11 B12     # a subset
  python3 tools/gate.py --fresh            # forget the previous summary

The summary is kept under the data root (gate/<preset>.json), never in the
repository. Exit status 0 when every benchmark's verdict is accepted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import api, truth  # noqa: E402
from lab import records  # noqa: E402
from lab.pipeline import run  # noqa: E402


def summary_path(preset: str) -> Path:
    return records.data_root() / "gate" / f"{preset}.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def accepted(ref: str, report: dict) -> bool:
    t = truth.info(ref)
    v = report["verdict"]
    if v["outcome"] not in t["verdict"]:
        return False
    return "failing_property" not in t or v.get("failing_property") == t["failing_property"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", choices=["full", "quick"], default="full")
    ap.add_argument("--only", nargs="*", help="benchmark ids (default: all)")
    ap.add_argument("--budget", type=float, default=7200.0, help="compute budget per benchmark, seconds")
    ap.add_argument("--fresh", action="store_true", help="ignore the previous summary")
    ap.add_argument("--adaptive", action="store_true", help="probe and refit clones that miss")
    ap.add_argument("--test-generation", type=int, default=0, metavar="N",
                    help="render each test split with generation N's seeds (a re-examination on test "
                         "material no earlier development has seen)")
    ap.add_argument("--exclude-family", action="append", default=[], metavar="FAMILY",
                    help="leave a training family out of every dataset (ablation)")
    args = ap.parse_args(argv)

    refs = args.only or api.available()
    tag = (args.preset + ("_adaptive" if args.adaptive else "")
           + (f"_test{args.test_generation}" if args.test_generation else "")
           + "".join(f"_no_{f}" for f in args.exclude_family))
    path = summary_path(tag)
    done = {} if args.fresh else load(path)
    for ref in refs:
        if ref in done:
            print(f"{ref}: {done[ref]['outcome']} (from the summary)", flush=True)
            continue
        t0 = time.monotonic()
        start = lambda m, ref=ref, t0=t0: print(f"  [{ref} {time.monotonic() - t0:7.0f}s] {m}", flush=True)
        report = run("benchmark", ref, preset=args.preset, budget_s=args.budget, progress=start,
                     adaptive=args.adaptive, exclude_families=tuple(args.exclude_family),
                     test_generation=args.test_generation)
        done[ref] = {"outcome": report["verdict"]["outcome"], "accepted": accepted(ref, report),
                     "report_id": report["id"], "seconds": round(time.monotonic() - t0),
                     "reasons": report["verdict"]["reasons"][:6],
                     "grade": (report["metrics"].get("grade") or {}).get("name"),
                     "grade_numeric": (report["metrics"].get("grade") or {}).get("numeric"),
                     "aliasing": (report["metrics"].get("oversampler") or {}),
                     "enhanced": {k: report["metrics"]["enhanced"][k] for k in ("outcome", "test_esr")}
                     if report["metrics"].get("enhanced") else None,
                     "adaptive": [{k: r.get(k) for k in ("round", "outcome", "diag_esr", "probes")}
                                  for r in report["metrics"].get("adaptive", [])] or None}
        save(path, done)
        print(f"{ref}: {done[ref]['outcome']} ({'accepted' if done[ref]['accepted'] else 'NOT accepted'}, "
              f"{done[ref]['seconds']} s)", flush=True)

    bad = [r for r in refs if not done[r]["accepted"]]
    print(f"\ngate ({tag}): {len(refs) - len(bad)} of {len(refs)} accepted"
          + (f"; not accepted: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
