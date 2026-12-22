#!/usr/bin/env python3
"""Enforce the import boundaries of the repository layout.

lab/ must reach benchmark processors only through the render interface, exactly
as it will reach a real plugin. So:
  * nothing under lab/ may import benchmarks.processors (or any submodule);
  * only lab/render/benchmark_backend.py may import benchmarks at all, and only
    the public entry point benchmarks.api.

The final exam must stay independent of development, so:
  * the fit stage (lab/fit/), adaptive experiments (lab/adaptive.py) and
    their diagnostics (lab/diagnose.py) may not import the exam,
    lab.validate.run, directly or by a relative import;
  * only lab/validate/run.py may open a DatasetView or a settings-grid
    GridView for the "exam" purpose, the one purpose that reaches the test
    split (and a grid's held-out settings).
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_BENCHMARK_IMPORTER = Path("lab/render/benchmark_backend.py")
ALLOWED_BENCHMARK_MODULE = "benchmarks.api"


def imported_modules(tree: ast.AST) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append((node.lineno, node.module))
            out += [(node.lineno, f"{node.module}.{a.name}") for a in node.names]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                "import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant):
            out.append((node.lineno, str(node.args[0].value)))
    return out


EXAM_MODULE = "lab.validate.run"
EXAM_OWNER = Path("lab/validate/run.py")


def _no_exam(rel: Path) -> bool:
    parts = rel.parts
    return (len(parts) > 2 and parts[:2] == ("lab", "fit")) or rel in (Path("lab/adaptive.py"),
                                                                       Path("lab/diagnose.py"))


def _absolute_imports(tree: ast.AST, rel: Path) -> list[tuple[int, str]]:
    """Every import as an absolute module name, relative ones resolved."""
    pkg = list(rel.with_suffix("").parts[:-1])
    if rel.name == "__init__.py":
        pkg = list(rel.parent.parts)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = pkg[:len(pkg) - (node.level - 1)] if node.level else []
            mod = ".".join(base + ([node.module] if node.module else []))
            out.append((node.lineno, mod))
            out += [(node.lineno, f"{mod}.{a.name}") for a in node.names]
    return out


def _exam_views(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in ("DatasetView", "GridView"):
            args = list(node.args[1:2]) + [k.value for k in node.keywords if k.arg == "purpose"]
            if any(isinstance(a, ast.Constant) and a.value == "exam" for a in args):
                lines.append(node.lineno)
    return lines


def check_exam(root: Path = ROOT) -> list[str]:
    problems = []
    for path in sorted((root / "lab").rglob("*.py")):
        rel = path.relative_to(root)
        tree = ast.parse(path.read_text(encoding="utf-8"), str(rel))
        if _no_exam(rel):
            for lineno, mod in _absolute_imports(tree, rel):
                if mod == EXAM_MODULE or mod.startswith(EXAM_MODULE + "."):
                    problems.append(f"{rel}:{lineno}: development code may not import the exam ({EXAM_MODULE})")
                    break
        if rel != EXAM_OWNER:
            problems += [f"{rel}:{n}: only {EXAM_OWNER} may open the test split (exam view)" for n in _exam_views(tree)]
    return problems


def check(root: Path = ROOT) -> list[str]:
    problems = check_exam(root)
    for path in sorted((root / "lab").rglob("*.py")):
        rel = path.relative_to(root)
        tree = ast.parse(path.read_text(encoding="utf-8"), str(rel))
        seen = set()
        for lineno, mod in imported_modules(tree):
            if lineno in seen:
                continue
            if mod == "benchmarks" or mod.startswith("benchmarks."):
                if mod.startswith("benchmarks.processors"):
                    problems.append(f"{rel}:{lineno}: lab/ may not import {mod}")
                elif rel != ALLOWED_BENCHMARK_IMPORTER:
                    problems.append(f"{rel}:{lineno}: only {ALLOWED_BENCHMARK_IMPORTER} may import benchmarks")
                elif not (mod == ALLOWED_BENCHMARK_MODULE or mod.startswith(ALLOWED_BENCHMARK_MODULE + ".")
                          or mod == "benchmarks"):
                    problems.append(f"{rel}:{lineno}: use {ALLOWED_BENCHMARK_MODULE}, not {mod}")
                if problems and problems[-1].startswith(f"{rel}:{lineno}:"):
                    seen.add(lineno)
    return problems


def main() -> int:
    problems = check()
    for p in problems:
        print(p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
