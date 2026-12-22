"""The private plugin catalogue.

Real plugins are known everywhere in the lab by anonymous ids: P001, P002
and so on, with a setting letter for each measured setting (P007-a is the
default setting, P007-b the next). The catalogue that maps an id to its
bundle, effect class and settings lives in the data root under
`private/catalogue.json` and never enters the repository, a record or a
report.

Adding a plugin also adds its names (effect class name, vendor and bundle
name) to the local name denylist, `privacy/names.txt`, so the privacy hooks
refuse them in commits. `check()` confirms that every name is on the
denylist and that no record in the data root mentions a name or a bundle
path.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import records

PID = re.compile(r"^P\d{3}$")
LABEL = re.compile(r"^(P\d{3})-([a-z])$")
#: a point of a settings grid: P002-drive40 is knob "drive" at 40
GRID_LABEL = re.compile(r"^(P\d{3})-([a-z]{2,12})(\d{1,4})$")
KNOB = re.compile(r"^[a-z]{2,12}$")
CATEGORY = re.compile(r"^[a-z][a-z -]{0,39}$")
MIN_NAME = 3            # shorter names are too common to deny
_SKIP_DIRS = {"private", "privacy"}
_OWN = {"plugprint"}     # the self-test plugin's vendor is this project


class CatalogueError(ValueError):
    pass


def path() -> Path:
    return records.data_root() / "private" / "catalogue.json"


def load() -> dict:
    p = path()
    if not p.exists():
        return {"entries": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def save(cat: dict) -> None:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cat, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def is_label(ref: str) -> bool:
    return bool(LABEL.match(ref) or GRID_LABEL.match(ref))


def _names_for(effect: dict, bundle: Path, extra: list[str]) -> list[str]:
    stem = bundle.name[:-len(bundle.suffix)] if bundle.suffix else bundle.name
    found = [effect.get("name") or "", effect.get("vendor") or "", stem, *extra]
    out: list[str] = []
    for n in found:
        n = " ".join(n.split())
        if len(n) >= MIN_NAME and n.casefold() not in _OWN | {o.casefold() for o in out}:
            out.append(n)
    return out


def denylist_path() -> Path:
    return records.data_root() / "privacy" / "names.txt"


def denied_names() -> set[str]:
    p = denylist_path()
    if not p.exists():
        return set()
    return {line.strip().casefold() for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def deny(names: list[str]) -> list[str]:
    """Append names missing from the local name denylist; returns those added."""
    have = denied_names()
    new = [n for n in names if n.casefold() not in have]
    if new:
        p = denylist_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        old = p.read_text(encoding="utf-8") if p.exists() else ""
        sep = "" if not old or old.endswith("\n") else "\n"
        p.write_text(old + sep + "".join(n + "\n" for n in new), encoding="utf-8")
    return new


def add(bundle: str | os.PathLike, category: str, class_index: int = 0, extra_names: list[str] = (),
        effects: list[dict] | None = None) -> str:
    """Catalogue one effect class of a bundle under the next free id."""
    bundle = Path(bundle).expanduser().resolve()
    if not CATEGORY.match(category):
        raise CatalogueError("a category is a few plain lower-case words, such as 'tape' or 'optical compressor'")
    if effects is None:
        from .render.plugin_backend import list_effects
        effects = list_effects(bundle)
    if not 0 <= class_index < len(effects):
        raise CatalogueError(f"the bundle has {len(effects)} effect classes")
    cat = load()
    for pid, e in cat["entries"].items():
        if e["bundle"] == str(bundle) and e["class_index"] == class_index:
            raise CatalogueError(f"already catalogued as {pid}")
    used = [int(k[1:]) for k in cat["entries"]]
    pid = f"P{(max(used) + 1 if used else 1):03d}"
    names = _names_for(effects[class_index], bundle, list(extra_names))
    cat["entries"][pid] = {"bundle": str(bundle), "class_index": class_index, "category": category,
                           "names": names, "settings": {"a": {"texts": [], "values": [], "note": "defaults"}}}
    save(cat)
    deny(names)
    return pid


def set_setting(label: str, texts: list[str] = (), values: list[str] = (), note: str = "") -> None:
    """Store the settings for one P-id setting letter. Letter a is the
    plugin's defaults and cannot be changed."""
    m = LABEL.match(label)
    if not m:
        raise CatalogueError(f"{label!r} is not a catalogue label such as P001-b")
    pid, letter = m.groups()
    if letter == "a":
        raise CatalogueError("setting a is the plugin's defaults")
    cat = load()
    entry = cat["entries"].get(pid)
    if entry is None:
        raise CatalogueError(f"{pid} is not in the catalogue")
    entry["settings"][letter] = {"texts": list(texts), "values": list(values), "note": note}
    save(cat)


def set_grid(pid: str, knob: str, values: list[int], held_out: list[int], text: str = "",
             value: str = "", scale: float = 100.0, base: str = "a", note: str = "") -> None:
    """Store a settings grid: one knob of `pid` at each of `values` (whole
    numbers in the knob's own units), on top of setting `base`. The knob is
    set either by display text (`text`, such as "Drive={v}") or by a
    normalised value (`value`, a parameter key; the setting is v / scale).
    `held_out` settings form the sealed test: they never enter fitting."""
    if not KNOB.match(knob):
        raise CatalogueError("a knob name is a short plain lower-case word, such as 'drive'")
    if bool(text) == bool(value):
        raise CatalogueError("give the knob as display text (Title={v}) or as a parameter key, not both")
    if text and "{v}" not in text:
        raise CatalogueError("the display text needs {v} where the knob value goes, such as 'Drive={v}'")
    values = sorted({int(v) for v in values})
    held = sorted({int(v) for v in held_out})
    if len(values) < 3:
        raise CatalogueError("a grid needs at least three settings")
    if not set(held) <= set(values):
        raise CatalogueError("held-out settings must be on the grid")
    if not held:
        raise CatalogueError("hold out at least one setting")
    if values[0] in held or values[-1] in held:
        # The ends are always fitted, so the exam checks settings between fitted ones.
        raise CatalogueError("held-out settings lie between fitted ones (not at the ends of the grid)")
    if any(v < 0 for v in values) or (value and any(v > scale for v in values)):
        raise CatalogueError(f"values run from 0 to {scale:g} for a normalised parameter")
    cat = load()
    entry = cat["entries"].get(pid)
    if entry is None:
        raise CatalogueError(f"{pid} is not in the catalogue")
    if base not in entry["settings"]:
        raise CatalogueError(f"{pid} has no setting {base}")
    entry.setdefault("grids", {})[knob] = {"values": values, "held_out": held, "text": text, "value": value,
                                           "scale": float(scale), "base": base, "note": note}
    save(cat)


def grid(pid: str, knob: str) -> dict:
    g = load()["entries"].get(pid, {}).get("grids", {}).get(knob)
    if g is None:
        raise CatalogueError(f"{pid} has no grid for {knob!r}")
    return g


def grid_points(pid: str, knob: str) -> list[dict]:
    """The grid's settings in order: label, knob value and role (fit or
    held_out)."""
    g = grid(pid, knob)
    return [{"label": f"{pid}-{knob}{v}", "value": v, "role": "held_out" if v in g["held_out"] else "fit"}
            for v in g["values"]]


def _override(items: list[str], key: str, item: str) -> list[str]:
    """Settings with any earlier entry for the same parameter replaced."""
    k = key.strip().casefold()
    return [i for i in items if i.partition("=")[0].strip().casefold() != k] + [item]


def resolve(label: str) -> dict:
    """bundle, class_index, texts and values for a label such as P001-b or a
    grid point such as P002-drive40."""
    gm = GRID_LABEL.match(label)
    if gm and not LABEL.match(label):
        pid, knob, v = gm.groups()
        g = grid(pid, knob)
        v = int(v)
        if v not in g["values"]:
            raise CatalogueError(f"{v} is not on {pid}'s {knob} grid ({', '.join(map(str, g['values']))})")
        out = resolve(f"{pid}-{g['base']}")
        if g["text"]:
            item = g["text"].replace("{v}", str(v))
            out["texts"] = _override(out["texts"], item.partition("=")[0], item)
            out["values"] = [i for i in out["values"]
                             if i.partition("=")[0].strip().casefold() != item.partition("=")[0].strip().casefold()]
        else:
            item = f"{g['value']}={v / g['scale']:.6g}"
            out["values"] = _override(out["values"], g["value"], item)
            out["texts"] = [i for i in out["texts"]
                            if i.partition("=")[0].strip().casefold() != g["value"].strip().casefold()]
        out["grid"] = {"knob": knob, "value": v, "held_out": v in g["held_out"]}
        return out
    m = LABEL.match(label)
    if not m:
        raise CatalogueError(f"{label!r} is not a catalogue label such as P001-b")
    pid, letter = m.groups()
    entry = load()["entries"].get(pid)
    if entry is None:
        raise CatalogueError(f"{pid} is not in the catalogue")
    st = entry["settings"].get(letter)
    if st is None:
        raise CatalogueError(f"{pid} has no setting {letter}")
    return {"bundle": entry["bundle"], "class_index": int(entry["class_index"]),
            "texts": list(st["texts"]), "values": list(st["values"]), "category": entry["category"]}


def category(label_or_pid: str) -> str | None:
    pid = label_or_pid.split("-")[0]
    e = load()["entries"].get(pid)
    return e["category"] if e else None


def _terms_pattern(terms: list[str]) -> re.Pattern | None:
    parts = []
    for t in terms:
        esc = re.escape(t)
        left = r"(?<![A-Za-z0-9])" if t[0].isalnum() else ""
        right = r"(?![A-Za-z0-9])" if t[-1].isalnum() else ""
        parts.append(left + esc + right)
    return re.compile("|".join(parts), re.I) if parts else None


def check() -> list[str]:
    """Problems found: names missing from the denylist, or a name or bundle
    path inside any file of the data root outside the private folders."""
    cat = load()
    problems: list[str] = []
    denied = denied_names()
    names, paths = [], []
    for pid, e in sorted(cat["entries"].items()):
        for n in e["names"]:
            names.append(n)
            if n.casefold() not in denied:
                problems.append(f"{pid}: a name is missing from the name denylist")
        paths.append(e["bundle"])
    pat = _terms_pattern(names + paths)
    if pat is None:
        return problems
    root = records.data_root()
    for dirpath, dirnames, files in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        if rel.parts and rel.parts[0] in _SKIP_DIRS:
            dirnames[:] = []
            continue
        for f in files:
            if not f.endswith((".json", ".txt", ".log", ".md", ".csv")):
                continue
            fp = Path(dirpath) / f
            try:
                text = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if pat.search(text):
                problems.append(f"{fp.relative_to(root)}: mentions a catalogued name or bundle path")
    return problems
