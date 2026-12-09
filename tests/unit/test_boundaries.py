import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_boundaries as cb  # noqa: E402


def write(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_repository_respects_boundaries():
    assert cb.check() == []


def test_violations_are_reported(tmp_path):
    write(tmp_path, "lab/analysis/x.py", "from benchmarks.processors import gain\n")
    write(tmp_path, "lab/fit/y.py", "import benchmarks.api\n")
    write(tmp_path, "lab/render/benchmark_backend.py", "from benchmarks import api\nimport importlib\n"
          "importlib.import_module('benchmarks.processors.core')\n")
    problems = cb.check(tmp_path)
    assert len(problems) == 3
