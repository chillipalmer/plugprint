import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_selftest_filter_header_is_current():
    """The self-test plugin's B06 filter must be the benchmark's own filter."""
    spec = importlib.util.spec_from_file_location("gen", ROOT / "tools" / "gen_selftest_fir.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    assert gen.HEADER.read_text(encoding="utf-8") == gen.render(), "run tools/gen_selftest_fir.py"
