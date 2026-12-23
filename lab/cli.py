"""Command line: plugprint measure | fit | exam | run | render | listening | export | report | plugin | pack | unpack."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import replace

from . import records


def _target(spec: str) -> tuple[str, str]:
    kind, _, ref = spec.partition(":")
    return ("benchmark", kind) if not ref else (kind, ref)


_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _plugin_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("plugin targets (plugin:NAME, where NAME is your own label or a catalogue "
                             "label such as P001-b, whose bundle and settings come from the catalogue)")
    g.add_argument("--bundle", help="path to the plugin bundle; it is never written to records")
    g.add_argument("--class", dest="class_index", type=int, default=0,
                   help="effect class index (see 'plugprint plugin effects')")
    g.add_argument("--set", dest="texts", action="append", default=[], metavar="PARAM=TEXT",
                   help="set a parameter to a value as the plugin displays it, such as 'Band 1 Gain=3.0'")
    g.add_argument("--set-value", dest="values", action="append", default=[], metavar="PARAM=0..1",
                   help="set a parameter by normalised value")


def _from_catalogue(args, ref: str) -> None:
    """Fill in the bundle, class and settings of a catalogue label (P001-b)
    when the command line gives no bundle."""
    from . import catalogue
    if getattr(args, "bundle", None) or not catalogue.is_label(ref):
        return
    try:
        c = catalogue.resolve(ref)
    except catalogue.CatalogueError as e:
        raise SystemExit(str(e)) from None
    args.bundle, args.class_index = c["bundle"], c["class_index"]
    if hasattr(args, "texts") and not (args.texts or args.values):
        args.texts, args.values = c["texts"], c["values"]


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
    _from_catalogue(args, ref)
    if not args.bundle:
        raise SystemExit("plugin targets need --bundle")
    if not _REF.match(ref):
        raise SystemExit("plugin labels use letters, digits, '.', '_' and '-' only")
    effects = list_effects(args.bundle)
    if not 0 <= args.class_index < len(effects):
        raise SystemExit(f"the bundle has {len(effects)} effect classes")
    path = records.data_root() / "targets" / f"{ref}.json"
    if getattr(args, "reuse_settings", False) and not (args.texts or args.values) and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("class_index") != args.class_index:
            raise SystemExit(f"'{ref}' was measured with effect class {old.get('class_index')}")
        target = TargetRef("plugin", ref, str(old.get("version") or "unknown"), "third_party")
        return kind, ref, PluginBackend(target, Path(args.bundle), args.class_index,
                                        params={int(k): float(v) for k, v in old["params"].items()})
    chosen, shown = resolve_settings(args.bundle, args.class_index, args.texts, args.values)
    settings = {"class_index": args.class_index, "version": effects[args.class_index].get("version") or "unknown",
                "params": {str(k): v for k, v in sorted(chosen.items())},
                "shown": {p["title"]: p.get("display") for p in shown if p["id"] in chosen}}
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


def _stored_backend(args):
    """The render backend for a target already measured: a benchmark, or a
    plugin with the settings stored under its label."""
    kind, ref = _target(args.target)
    if kind != "plugin":
        from .render import open_backend
        return open_backend(kind, ref)
    from pathlib import Path

    from .render.base import TargetRef
    from .render.plugin_backend import PluginBackend
    _from_catalogue(args, ref)
    if not args.bundle:
        raise SystemExit("plugin targets need --bundle")
    path = records.data_root() / "targets" / f"{ref}.json"
    if not _REF.match(ref) or not path.exists():
        raise SystemExit(f"no stored settings for '{ref}'")
    st = json.loads(path.read_text(encoding="utf-8"))
    params = {int(k): float(v) for k, v in st["params"].items()}
    target = TargetRef("plugin", ref, str(st.get("version") or "unknown"), "third_party")
    return PluginBackend(target, Path(args.bundle), int(st["class_index"]), params=params)


def render_file(args) -> dict:
    """Render a sound file through a target or a clone, offline, and write the
    result as 32-bit float at the same sample rate and length. Multichannel
    input is mixed to mono first. Reported latency is removed, so the output
    lines up with the input as a host with delay compensation would play it."""
    import numpy as np
    import soundfile as sf

    from .render import render
    x, sr = sf.read(args.input, dtype="float32", always_2d=True)
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if args.target.startswith("model:"):
        from .package import load_package
        from .validate.backend import ModelBackend
        mid = args.target.partition(":")[2]
        man, _ = load_package(mid)
        limit = float(man["runtime_limits"]["max_input_peak"])
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > limit:
            raise SystemExit(f"input peak {peak:.3g} is above the clone's limit of {limit:g}")
        knob = getattr(args, "knob", None)
        if knob is not None and "knob" not in (man.get("config") or {}):
            raise SystemExit(f"{mid} has no knob: --knob is for models fitted on a settings grid")

        def clone():
            m = load_package(mid)[1]
            return m.set_knob(knob) if knob is not None else m
        backend = ModelBackend(clone, man["latency_samples"],
                               man.get("extra_delay_samples", 0), mid, man["provenance"])
    else:
        backend = _backend(args)[2]
    tail = int(args.tail * sr)
    res = render(backend, x, sample_rate=sr, block_size=args.block, tail=tail + 16384)
    if not res.ok:
        raise SystemExit(f"render failed: {res.non_finite} non-finite samples, truncated {res.truncated}")
    lat = int(res.reported_latency or 0)
    y = res.output[lat:lat + len(x) + tail]
    sf.write(args.output, y, sr, subtype="FLOAT", format="WAV")
    return {"samples": len(y), "sample_rate": sr, "latency_removed": lat,
            "peak_in": float(np.max(np.abs(x))) if len(x) else 0.0,
            "peak_out": float(np.max(np.abs(y))) if len(y) else 0.0}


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
    con = mt.get("consistency")
    if con:
        print("\n  render consistency (describes the target, not the clone): "
              + ("same in every variant" if con["consistent"] else "DIFFERS"))
        for r in con["rows"]:
            if not r["applicable"]:
                res = "not offered"
            elif r.get("reason"):
                res = r["reason"]
            else:
                val = "identical" if r["null_db"] is None and r.get("passed") else f"{r['null_db']} dB"
                res = f"null {val}, limit {r['limit_db']} dB, " + ("same" if r["passed"] else "DIFFERS")
            print(f"    {r['what']}: {res}")
    for r in mt.get("adaptive", []):
        esr = r.get("diag_esr")
        print(f"  adaptive round {r['round']}: {r['outcome']} on diagnostics, diagnostic ESR "
              f"{'n/a' if esr is None else format(esr, '.3g')}"
              + (f", {r['probes']} probes" if r.get("probes") else "") + f" (capture {r['capture_id']})")
    g = mt.get("grade")
    if g:
        prov = " (provisional)" if g.get("provisional") else ""
        print(f"\n  grade: {g['name'] or 'none'} absolute, {g.get('relative') or 'none'} relative to the "
              f"target's repeatability{prov}")
        if g.get("awaiting_listening"):
            print(f"    meets the {g['awaiting_listening']} numbers; that grade needs a blind listening record")
        lim = ", ".join(f"{k} {val:.0e}" for k, val in g["limits"].items())
        print(f"    test ESR limits: {lim}"
              + (f"; raised by the repeatability floor: {', '.join(g['capped_by_floor'])}" if g["capped_by_floor"] else ""))
        asp = g.get("aspects") or {}
        if asp:
            print("    aspects: " + ", ".join(f"{k} {v or 'none'}" for k, v in asp.items()))
        if g.get("precision_db"):
            print(f"    precision target met: -{g['precision_db']:.0f} dB ESR")
    print()
    for r in v.get("reasons", []):
        print(f"  - {r}")
    if v.get("suggested_mode"):
        print(f"  suggested capture mode: {v['suggested_mode']}")


def _catalogue(args) -> int:
    from . import catalogue
    try:
        if args.action == "add":
            pid = catalogue.add(args.bundle, args.category, args.class_index, args.names)
            print(pid)
        elif args.action == "setting":
            c = catalogue.resolve(args.label.split("-")[0] + "-a")
            from .render.plugin_backend import resolve_settings
            _, shown = resolve_settings(c["bundle"], c["class_index"], args.texts, args.values)
            catalogue.set_setting(args.label, args.texts, args.values, args.note)
            keys = {k.partition("=")[0] for k in args.texts + args.values}
            from .render.plugin_backend import find_param
            for k in sorted(keys):
                q = find_param(shown, k)
                print(f"  {q['title']}: {q.get('display')}", file=sys.stderr)
        elif args.action == "grid":
            if args.texts and args.values:
                raise SystemExit("give the knob as --set or as --set-value, not both")
            text = args.texts[0] if args.texts else ""
            value = args.values[0] if args.values else ""
            if not (text or value):
                raise SystemExit("give the knob as --set 'Title={v}' or --set-value KEY")
            catalogue.set_grid(args.pid, args.knob, args.grid_values, args.held_out, text=text, value=value,
                               scale=args.scale, base=args.base, note=args.note)
            # Confirm the knob lands at both ends of the grid.
            from .render.plugin_backend import find_param, resolve_settings
            for pt in (catalogue.grid_points(args.pid, args.knob)[0], catalogue.grid_points(args.pid, args.knob)[-1]):
                c = catalogue.resolve(pt["label"])
                _, shown = resolve_settings(c["bundle"], c["class_index"], c["texts"], c["values"])
                key = (text or value).partition("=")[0]
                print(f"  {pt['label']}: {find_param(shown, key).get('display')}", file=sys.stderr)
        elif args.action == "list":
            for pid, e in sorted(catalogue.load()["entries"].items()):
                print(f"{pid}  {e['category']:24} {' / '.join(e['names'])}")
                for letter, st in sorted(e["settings"].items()):
                    print(f"      {letter}: {st.get('note') or ''}  {' '.join(st['texts'] + st['values'])}")
                for knob, g in sorted(e.get("grids", {}).items()):
                    print(f"      grid {knob} on {g['base']}: {' '.join(map(str, g['values']))} "
                          f"(held out {' '.join(map(str, g['held_out']))})")
        else:
            problems = catalogue.check()
            for p in problems:
                print(p)
            print("catalogue check: " + ("ok" if not problems else f"{len(problems)} problems"))
            return 1 if problems else 0
    except catalogue.CatalogueError as e:
        raise SystemExit(str(e)) from None
    return 0


def _grid(args, say) -> int:
    from . import catalogue, grid
    try:
        pts = grid.points(args.pid, args.knob)
    except catalogue.CatalogueError as e:
        raise SystemExit(str(e)) from None
    if args.capture:
        from .capture import run_capture
        from .dataset import DatasetConfig
        from .measure import MeasureConfig
        from .capture import dataset_config_for, load_capture
        first = next((p.capture_id for p in pts if p.capture_id), None)
        for p in pts:
            if p.capture_id:
                continue
            say(f"capturing {p.label}")
            sub = argparse.Namespace(target=f"plugin:{p.label}", bundle=None, class_index=0, texts=[], values=[])
            # Every setting from the first one's dataset settings, peak level
            # included: the grid shares its signals.
            cfg = DatasetConfig.preset(args.preset)
            if first:
                cfg = replace(cfg, max_peak_dbfs=dataset_config_for(load_capture(first)).max_peak_dbfs)
            cap = run_capture(_backend(sub)[2], MeasureConfig.preset(args.preset), cfg, progress=say,
                              keep_peak=first is not None)
            first = first or cap.record["id"]
        pts = grid.points(args.pid, args.knob)
    if args.new_test:
        from .capture import load_capture, new_test_split
        for p in pts:
            if p.capture_id is None:
                continue
            cap = load_capture(p.capture_id)
            if int(cap.record.get("test_generation", 0)) >= args.new_test:
                continue
            say(f"new test split for {p.label}: generation {args.new_test}")
            sub = argparse.Namespace(target=f"plugin:{p.label}", bundle=None, class_index=0, texts=[], values=[])
            new_test_split(cap, _backend(sub)[2], progress=say, generation=args.new_test)
        pts = grid.points(args.pid, args.knob)
    for p in pts:
        print(f"{p.label:18} {p.role:9} {p.capture_id or '-'}")
    problems = grid.check_shared(pts)
    for msg in problems:
        print(msg)
    print("grid: " + ("ready" if not problems else f"{len(problems)} problems"))
    if problems:
        return 1
    if args.fit:
        from .fit.grid import fit_grid
        res = fit_grid(args.pid, args.knob, budget_s=args.budget, quick=args.quick, progress=say,
                       form=args.form, leave_out=args.leave_out, repeat_from=args.repeat_from,
                       repeat=args.repeat, init_model=args.init, window_s=args.window,
                       pre_emphasis=args.pre_emphasis)
        print(f"model {res.manifest['id']}: mean dev ESR {res.dev_esr:.3e} over the fit settings")
        for label, v in res.dev_by_setting.items():
            note = "  (left out of training)" if label in (args.leave_out or []) else ""
            print(f"  {label:18} dev ESR {v:.3e}{note}")
    if args.exam:
        from .validate.run import exam_grid
        reps = exam_grid(args.pid, args.knob, args.exam, progress=say, only=args.only or None)
        for r in reps:
            g = r["metrics"]["grid"]
            fails = ", ".join(c["check"] for c in r["failure_cases"]) or "-"
            print(f"{r['target']['ref']:18} {g['role']:9} test ESR {r['metrics']['test_esr']:.3e}  "
                  f"{r['verdict']['outcome']:20} {r['id']}  failing: {fails}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="plugprint", description="Measure, clone and validate audio effects.")
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("measure", help="run the measurement protocol and render the dataset")
    p.add_argument("target", help="benchmark id such as B06, or kind:ref")
    p.add_argument("--preset", choices=["full", "quick"], default="full")
    p.add_argument("--add-family", action="append", default=[], metavar="FAMILY",
                   help="add an optional training family, such as decays (ringing notes)")
    _plugin_args(p)

    p = sub.add_parser("fit", help="fit a model to a capture")
    p.add_argument("capture")
    p.add_argument("--budget", type=float, default=7200.0, help="compute budget in seconds")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--grade", choices=["functional", "close", "transparent", "reference"],
                   help="keep refining past pass until this fidelity grade or the budget")

    p = sub.add_parser("exam", aliases=["validate"],
                       help="the final exam: a frozen model package against its capture's sealed test split")
    p.add_argument("capture")
    p.add_argument("model")
    p.add_argument("--new-test", action="store_true",
                   help="render a new test generation through the target first (needs the target: "
                        "--target, and --bundle for a plugin, whose stored settings are reused)")
    p.add_argument("--target", help="benchmark id such as B06, or plugin:NAME")
    p.add_argument("--bundle", help="path to the plugin bundle; it is never written to records")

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
    p.add_argument("--add-family", action="append", default=[], metavar="FAMILY",
                   help="add an optional training family, such as decays (ringing notes)")
    _plugin_args(p)

    p = sub.add_parser("render", help="render a sound file through a target or a clone")
    p.add_argument("target", help="benchmark id, plugin:LABEL (stored settings are reused when no --set is "
                                  "given) or model:ID")
    p.add_argument("input")
    p.add_argument("output", help="written as 32-bit float WAV")
    p.add_argument("--tail", type=float, default=0.0, help="seconds of silence rendered after the input")
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--knob", type=float, metavar="VALUE",
                   help="for a model fitted on a settings grid: the knob value to play it at")
    _plugin_args(p)
    p.set_defaults(reuse_settings=True)

    p = sub.add_parser("listening", help="record a blind ABX listening test of a clone")
    p.add_argument("model")
    p.add_argument("--clip", action="append", required=True, metavar="NAME:TRIALS:CORRECT",
                   help="one clip's result, such as 'low pluck:16:9'")
    p.add_argument("--note", default="")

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

    p = sub.add_parser("catalogue", help="the private catalogue of real plugins under anonymous ids")
    csub = p.add_subparsers(dest="action", required=True)
    q = csub.add_parser("add", help="catalogue an effect class; prints its new id")
    q.add_argument("bundle")
    q.add_argument("--category", required=True, help="plain words such as 'tape' or 'optical compressor'")
    q.add_argument("--class", dest="class_index", type=int, default=0)
    q.add_argument("--name", dest="names", action="append", default=[],
                   help="another name to keep out of the repository (product family, short name)")
    q = csub.add_parser("setting", help="store the settings of a label such as P001-b")
    q.add_argument("label")
    q.add_argument("--set", dest="texts", action="append", default=[], metavar="PARAM=TEXT")
    q.add_argument("--set-value", dest="values", action="append", default=[], metavar="PARAM=0..1")
    q.add_argument("--note", default="")
    q = csub.add_parser("grid", help="store a settings grid: one knob at several values, some held out")
    q.add_argument("pid")
    q.add_argument("knob", help="a short plain name for the knob, such as drive")
    q.add_argument("--values", dest="grid_values", type=int, nargs="+", required=True,
                   help="knob values in its own units, such as 0 20 40 60 80 100")
    q.add_argument("--held-out", type=int, nargs="+", required=True,
                   help="settings kept out of fitting as the sealed test (between fitted ones)")
    q.add_argument("--set", dest="texts", action="append", default=[], metavar="'PARAM={v}'",
                   help="set the knob by display text, with {v} for the value")
    q.add_argument("--set-value", dest="values", action="append", default=[], metavar="PARAM",
                   help="set the knob by normalised value: value / --scale")
    q.add_argument("--scale", type=float, default=100.0)
    q.add_argument("--base", default="a", help="the setting letter the grid starts from (default a)")
    q.add_argument("--note", default="")
    csub.add_parser("list", help="show the catalogue (private: do not paste it anywhere public)")
    csub.add_parser("check", help="names on the denylist, and no name or bundle path in any record")

    p = sub.add_parser("grid", help="a settings grid's points, captures and held-out settings")
    p.add_argument("pid")
    p.add_argument("knob")
    p.add_argument("--capture", action="store_true", help="capture every setting that has no capture yet")
    p.add_argument("--preset", choices=["full", "quick"], default="full")
    p.add_argument("--new-test", type=int, metavar="GEN",
                   help="render test generation GEN for every setting that has an older one, so an exam "
                        "sees test signals no earlier exam has seen")
    p.add_argument("--fit", action="store_true",
                   help="fit one knob-conditioned model on the fit settings (held-out ones are never opened)")
    p.add_argument("--budget", type=float, default=3600.0, help="fit budget in seconds")
    p.add_argument("--quick", action="store_true", help="a tiny fit, for trying the pipeline")
    p.add_argument("--form", choices=["inputs", "gain"], default="inputs",
                   help="how the model takes the knob: as inputs, or also as learned input and output gains")
    p.add_argument("--repeat-from", type=float, metavar="VALUE",
                   help="with --fit: draw settings at or above this knob value more often in training")
    p.add_argument("--repeat", type=int, default=2, help="how many times as often (with --repeat-from)")
    p.add_argument("--window", type=float, metavar="SECONDS",
                   help="with --fit: length of each training window (default about 0.085 s); a slow "
                        "release needs windows longer than it")
    p.add_argument("--pre-emphasis", type=float, default=0.0, metavar="A",
                   help="with --fit: weight the treble in half the loss (e[n] - A e[n-1]; 0.85 is usual)")
    p.add_argument("--init", metavar="MODEL", help="with --fit: continue from an earlier model of this grid")
    p.add_argument("--leave-out", nargs="+", metavar="LABEL", default=[],
                   help="with --fit: fit settings to leave out of training and only score on dev "
                        "(a check of settings in between; the package cannot be examined)")
    p.add_argument("--exam", metavar="MODEL",
                   help="examine a knob-conditioned model on every setting's sealed test split")
    p.add_argument("--only", nargs="+", metavar="LABEL", help="with --exam: only these settings")

    sub.add_parser("sweep-report", help="summarise a sweep of catalogued plugins (see tools/sweep.py)")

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
                          replace(DatasetConfig.preset(args.preset), extra_families=tuple(args.add_family)),
                          progress=say)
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
    elif args.cmd in ("exam", "validate"):
        from .capture import load_capture, new_test_split
        from .package import load_package
        from .validate.run import validate
        cap = load_capture(args.capture)
        if args.new_test:
            if not args.target:
                raise SystemExit("--new-test needs --target")
            cap = new_test_split(cap, _stored_backend(args), progress=say)
            print(f"new test generation {cap.record['test_generation']}: capture {cap.record['id']}",
                  file=sys.stderr)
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
                  grade=args.grade, adaptive=args.adaptive, exclude_families=tuple(args.exclude_family),
                  extra_families=tuple(args.add_family))
        print_report(rep)
    elif args.cmd == "render":
        info = render_file(args)
        say(f"wrote {info['samples']} samples, peak in {info['peak_in']:.3g}, out {info['peak_out']:.3g}, "
            f"latency removed {info['latency_removed']}")
    elif args.cmd == "listening":
        from .validate import listening
        clips = []
        for spec in args.clip:
            name, _, rest = spec.rpartition(":")
            name, _, trials = name.rpartition(":")
            clips.append({"name": name, "trials": int(trials), "correct": int(rest)})
        rec = listening.save(args.model, clips, args.note)
        for c in rec["clips"]:
            print(f"  {c['name']}: {c['correct']} of {c['trials']}, p = {c['p_value']:.3f}"
                  + (" (told apart)" if c["told_apart"] else ""))
        print("transparent grade allowed" if rec["transparent"] else
              "transparent grade not allowed: " + "; ".join(rec["reasons"]))
        print("run 'plugprint exam' again to grade with this record")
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
    elif args.cmd == "sweep-report":
        from .sweep_report import write
        public, private = write()
        print(public.read_text(encoding="utf-8"))
        print(f"anonymous summary: {public}\nprivate report: {private}")
    elif args.cmd == "catalogue":
        return _catalogue(args)
    elif args.cmd == "grid":
        return _grid(args, say)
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
