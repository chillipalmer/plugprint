"""Command line: plugprint measure | fit | validate | run | export | report."""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import records


def _target(spec: str) -> tuple[str, str]:
    kind, _, ref = spec.partition(":")
    return ("benchmark", kind) if not ref else (kind, ref)


def _say(quiet: bool):
    start = time.monotonic()
    return (lambda msg: None) if quiet else (lambda msg: print(f"[{time.monotonic() - start:7.1f}s] {msg}",
                                                                file=sys.stderr, flush=True))


def print_report(rep: dict) -> None:
    v = rep["verdict"]
    print(f"{rep['target']['ref']}: {v['outcome'].upper()}"
          + (f" ({v['failing_property']})" if v.get("failing_property") else ""))
    print(f"report {rep['id']}  capture {rep['capture_id']}  model {rep['model_id']}")
    rows = [c for c in rep["checks"] if c.get("applicable", True)]
    if rows:
        print(f"\n  {'check':28} {'measured':>14} {'limit':>12}  result")
        for c in rows:
            val = c["value"]
            val = f"{val:.4g}" if isinstance(val, float) else str(val)
            lim = c["limit"]
            lim = f"{lim:.4g}" if isinstance(lim, float) else str(lim)
            res = "pass" if c["passed"] else "FAIL"
            extra = f"  {c['failing']}" if c.get("failing") else ""
            print(f"  {c['name']:28} {val:>14} {lim:>12}  {res}{extra}")
    print()
    for r in v.get("reasons", []):
        print(f"  - {r}")
    if v.get("suggested_mode"):
        print(f"  suggested capture mode: {v['suggested_mode']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="plugprint", description="Measure, clone and validate audio effects.")
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("measure", help="run the measurement protocol and render the dataset")
    p.add_argument("target", help="benchmark id such as B06, or kind:ref")
    p.add_argument("--preset", choices=["full", "quick"], default="full")

    p = sub.add_parser("fit", help="fit a model to a capture")
    p.add_argument("capture")
    p.add_argument("--budget", type=float, default=7200.0, help="compute budget in seconds")
    p.add_argument("--quick", action="store_true")

    p = sub.add_parser("validate", help="validate a model package against its capture")
    p.add_argument("capture")
    p.add_argument("model")

    p = sub.add_parser("run", help="measure, fit and validate in one go")
    p.add_argument("target")
    p.add_argument("--preset", choices=["full", "quick"], default="full")
    p.add_argument("--budget", type=float, default=7200.0)

    p = sub.add_parser("export", help="copy a model package out of the data root")
    p.add_argument("model")
    p.add_argument("destination")
    p.add_argument("--allow-third-party", action="store_true",
                   help="override the export refusal for one third-party package")

    p = sub.add_parser("report", help="print a stored report")
    p.add_argument("report")
    p.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    say = _say(args.quiet)

    if args.cmd == "measure":
        from .capture import run_capture
        from .dataset import DatasetConfig
        from .measure import MeasureConfig
        from .render import open_backend
        cap = run_capture(open_backend(*_target(args.target)), MeasureConfig.preset(args.preset),
                          DatasetConfig.preset(args.preset), progress=say)
        print(cap.record["id"])
        print(json.dumps({k: v for k, v in cap.record["profile"].items() if k != "evidence"}, indent=2))
    elif args.cmd == "fit":
        from .capture import load_capture
        from .fit.refine import refine
        from .package import save_package
        cap = load_capture(args.capture)
        fit = refine(cap, budget_s=args.budget, quick=args.quick, progress=say)
        man = save_package(fit.model, capture=cap.record,
                           config_extra={"fit": {"dev_esr_history": fit.history, "stop_reason": fit.stop_reason,
                                                 "budget_exhausted": fit.budget_exhausted,
                                                 "seconds": round(fit.seconds, 1)}})
        print(man["id"])
    elif args.cmd == "validate":
        from .capture import load_capture
        from .package import load_package
        from .validate.run import validate
        cap = load_capture(args.capture)
        man, model = load_package(args.model)
        fit = man["config"].get("fit", {})
        rep = validate(cap, man, model, fit_history=fit.get("dev_esr_history", []),
                       budget_exhausted=fit.get("budget_exhausted", True), stalled=fit.get("stalled", False),
                       progress=say)
        print_report(rep)
    elif args.cmd == "run":
        from .pipeline import run
        rep = run(*_target(args.target), preset=args.preset, budget_s=args.budget, progress=say)
        print_report(rep)
    elif args.cmd == "export":
        from .package import export_package
        out = export_package(args.model, args.destination, allow_third_party=args.allow_third_party)
        print(f"exported {out.name}")
    elif args.cmd == "report":
        rep = records.read_record("reports", args.report)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print_report(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
