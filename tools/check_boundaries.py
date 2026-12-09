#!/usr/bin/env python3
"""Enforce the import boundaries of the repository layout.

lab/ must reach benchmark processors only through the render interface, exactly
as it will reach a real plugin. So:
  * nothing under lab/ may import benchmarks.processors (or any submodule);
  * only lab/render/benchmark_backend.py may import benchmarks at all, and only
    the public entry point benchmarks.api.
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


def check(root: Path = ROOT) -> list[str]:
    problems = []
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
