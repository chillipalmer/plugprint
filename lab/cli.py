"""Command line: plugprint measure | fit | validate | run | export | report | plugin | pack | unpack."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time

from . import records


def _target(spec: str) -> tuple[str, str]:
    kind, _, ref = spec.partition(":")
    return ("benchmark", kind) if not ref else (kind, ref)


_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _plugin_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("plugin targets (plugin:NAME, where NAME is your own label)")
    g.add_argument("--bundle", help="path to the plugin bundle; it is never written to records")
    g.add_argument("--class", dest="class_index", type=int, default=0,
                   help="effect class index (see 'plugprint plugin effects')")
    g.add_argument("--set", dest="texts", action="append", default=[], metavar="PARAM=TEXT",
                   help="set a parameter to a value as the plugin displays it, such as 'Band 1 Gain=3.0'")
    g.add_argument("--set-value", dest="values", action="append", default=[], metavar="PARAM=0..1",
                   help="set a parameter by normalised value")


def _backend(args):
    """The render backend for a target spec, with plugin settings applied.
    Plugin settings are kept under targets/NAME.json in the data root
    (class, parameter ids and values, never the bundle path)."""
    kind, ref = _target(args.target)
    if kind != "plugin":
        from .render import open_backend
        return kind, ref, open_backend(kind, ref)
    from pathlib import Path

    from .render.base import TargetRef
    from .render.plugin_backend import PluginBackend, list_effects, resolve_settings
    if not args.bundle:
        raise SystemExit("plugin targets need --bundle")
    if not _REF.match(ref):
        raise SystemExit("plugin labels use letters, digits, '.', '_' and '-' only")
    effects = list_effects(args.bundle)
    if not 0 <= args.class_index < len(effects):
        raise SystemExit(f"the bundle has {len(effects)} effect classes")
    chosen, shown = resolve_settings(args.bundle, args.class_index, args.texts, args.values)
    settings = {"class_index": args.class_index, "version": effects[args.class_index].get("version") or "unknown",
                "params": {str(k): v for k, v in sorted(chosen.items())},
                "shown": {p["title"]: p.get("display") for p in shown if p["id"] in chosen}}
    path = records.data_root() / "targets" / f"{ref}.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("params") != settings["params"] or old.get("class_index") != args.class_index:
            raise SystemExit(f"'{ref}' was measured with other settings; use a new label")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    for title, text in settings["shown"].items():
        print(f"  {title}: {text}", file=sys.stderr)
    target = TargetRef("plugin", ref, str(settings["version"]), "third_party")
    return kind, ref, PluginBackend(target, Path(args.bundle), args.class_index, params=chosen)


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
    mt = rep.get("metrics", {})
    if mt.get("aliasing_mode"):
        o = mt.get("oversampler") or {}
        filt = o.get("filter") or {}
        how = ("no oversampling" if filt.get("kind") == "none" or o.get("factor") == 1 else
               f"{o.get('factor')}x " + ("Kaiser, " + f"{filt['taps_per_phase']} taps per phase, {filt['stop_db']:.0f} dB"
                                          if filt.get("kind") == "kaiser" else "half-band cascade"))
        print(f"\n  aliasing: {mt['aliasing_mode']} ({how})")
    if mt.get("enhanced"):
        e = mt["enhanced"]
        print(f"  enhanced clone {e['model_id']}: {e['outcome']}, test ESR {e['test_esr']:.3g}, "
              f"grade {e['grade'] or 'none'} (report {e['report_id']})")
    for r in mt.get("adaptive", []):
        esr = r.get("test_esr")
        print(f"  adaptive round {r['round']}: {r['outcome']}, test ESR "
              f"{'n/a' if esr is None else format(esr, '.3g')}"
              + (f", {r['probes']} probes" if r.get("probes") else "") + f" (capture {r['capture_id']})")
    g = mt.get("grade")
    if g:
        lim = ", ".join(f"{k} {val:.0e}" for k, val in g["limits"].items())
        print(f"\n  grade: {g['name'] or 'none'}  ({lim}"
              + (f"; raised by the repeatability floor: {', '.join(g['capped_by_floor'])}" if g["capped_by_floor"] else "")
              + ")")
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
    _plugin_args(p)

    p = sub.add_parser("fit", help="fit a model to a capture")
    p.add_argument("capture")
    p.add_argument("--budget", type=float, default=7200.0, help="compute budget in seconds")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--grade", choices=["functional", "close", "transparent", "reference"],
                   help="keep refining past pass until this fidelity grade or the budget")

    p = sub.add_parser("validate", help="validate a model package against its capture")
    p.add_argument("capture")
    p.add_argument("model")

    p = sub.add_parser("run", help="measure, fit and validate in one go")
    p.add_argument("target")
    p.add_argument("--preset", choices=["full", "quick"], default="full")
    p.add_argument("--budget", type=float, default=7200.0)
    p.add_argument("--grade", choices=["functional", "close", "transparent", "reference"],
                   help="keep refining past pass until this fidelity grade or the budget")
    p.add_argument("--adaptive", action="store_true",
                   help="when the clone misses, probe the target where it missed and fit again")
    p.add_argument("--exclude-family", action="append", default=[], metavar="FAMILY",
                   help="leave a training family out of the dataset (ablation)")
    _plugin_args(p)

    p = sub.add_parser("export", help="copy a model package out of the data root")
    p.add_argument("model")
    p.add_argument("destination")
    p.add_argument("--allow-third-party", action="store_true",
                   help="override the export refusal for one third-party package")

    p = sub.add_parser("report", help="print a stored report")
    p.add_argument("report")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("plugin", help="look inside a plugin bundle")
    p.add_argument("what", choices=["effects", "params"])
    p.add_argument("bundle")
    p.add_argument("--class", dest="class_index", type=int, default=0)

    p = sub.add_parser("pack", help="write a capture and everything it needs into one file")
    p.add_argument("capture")
    p.add_argument("destination", help="file or directory")

    p = sub.add_parser("unpack", help="add a packed capture to this data root")
    p.add_argument("archive")

    args = ap.parse_args(argv)
    say = _say(args.quiet)

    if args.cmd == "measure":
        from .capture import run_capture
        from .dataset import DatasetConfig
        from .measure import MeasureConfig
        cap = run_capture(_backend(args)[2], MeasureConfig.preset(args.preset),
                          DatasetConfig.preset(args.preset), progress=say)
        print(cap.record["id"])
        print(json.dumps({k: v for k, v in cap.record["profile"].items() if k != "evidence"}, indent=2))
    elif args.cmd == "fit":
        from .capture import load_capture
        from .fit.refine import refine
        from .package import save_package
        cap = load_capture(args.capture)
        fit = refine(cap, budget_s=args.budget, quick=args.quick, progress=say, grade=args.grade)
        man = save_package(fit.model, capture=cap.record,
                           config_extra={"fit": {"dev_esr_history": fit.history, "stop_reason": fit.stop_reason,
                                                 "budget_exhausted": fit.budget_exhausted,
                                                 "stalled": fit.stalled,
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
                       progress=say, aliasing_mode=man["config"].get("aliasing_mode", "authentic"))
        print_report(rep)
    elif args.cmd == "run":
        from .pipeline import run
        kind, ref, backend = _backend(args)
        rep = run(kind, ref, preset=args.preset, budget_s=args.budget, progress=say, backend=backend,
                  grade=args.grade, adaptive=args.adaptive, exclude_families=tuple(args.exclude_family))
        print_report(rep)
    elif args.cmd == "export":
        from .package import export_package
        out = export_package(args.model, args.destination, allow_third_party=args.allow_third_party)
        print(f"exported {out.name}")
    elif args.cmd == "plugin":
        from .render.plugin_backend import PluginBackend, list_effects
        if args.what == "effects":
            for i, e in enumerate(list_effects(args.bundle)):
                print(f"{i:3}  {e.get('name')}  ({e.get('sub_categories')}, version {e.get('version')})")
        else:
            from pathlib import Path

            from .render.base import TargetRef
            inst = PluginBackend(TargetRef("plugin", "probe", "0", "third_party"), Path(args.bundle),
                                 args.class_index).new_instance(48000)
            try:
                for q in inst.params():
                    kind = "switch" if q["steps"] == 1 else (f"{q['steps'] + 1} steps" if q["steps"] else "")
                    print(f"{q['id']:>10}  {q['title']:32} {q.get('display') or '':>14} {q['units']:6} {kind}")
            finally:
                inst.close()
    elif args.cmd == "pack":
        from .transfer import pack
        print(pack(args.capture, args.destination))
    elif args.cmd == "unpack":
        from .transfer import unpack
        print(unpack(args.archive))
    elif args.cmd == "report":
        rep = records.read_record("reports", args.report)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print_report(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
