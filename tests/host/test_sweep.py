"""The sweep runner against the self-test plugin: a clean run is recorded
with its report, a crashing plugin is recorded as failed without stopping
the sweep, and a second call resumes instead of running again."""
import importlib.util
import json
from pathlib import Path

from lab import catalogue, records

from .test_plugin_host import BUNDLE, pytestmark  # noqa: F401  (same skip rule)

REPO = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("sweep", REPO / "tools" / "sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)


def test_sweep_runs_records_failures_and_resumes(tmp_path, capsys):
    good = catalogue.add(BUNDLE, "clean eq", 0)
    bad = catalogue.add(BUNDLE, "utility", 2)
    catalogue.set_setting(f"{bad}-b", values=["Fault=0.333"], note="crashes")
    plan = tmp_path / "plan.txt"
    plan.write_text(f"# pilot\n{bad}-b\n{good}-a\n")
    assert sweep.main([str(plan), "--preset", "quick", "--budget", "120", "--without-neural"]) == 0
    runs = json.loads((records.data_root() / "sweep" / "state.json").read_text())["runs"]
    assert runs[f"{bad}-b"]["status"] == "failed"
    assert str(BUNDLE) not in json.dumps(runs)
    assert runs[f"{good}-a"]["status"] == "done" and runs[f"{good}-a"]["report"].startswith("rep_")
    assert runs[f"{good}-a"]["outcome"] in ("pass", "pass_with_limits")
    assert (records.data_root() / "private" / "sweep-logs" / f"{good}-a.log").exists()
    capsys.readouterr()
    assert sweep.main([str(plan), "--dry-run"]) == 0
    assert "2 already run, 0 to run" in capsys.readouterr().out
    assert sweep.main([str(plan), "--dry-run", "--retry-failed"]) == 0
    assert capsys.readouterr().out.strip().endswith(f"{bad}-b")
    assert sweep.main([str(plan), "--dry-run", "--again", "--only", f"{good}-a"]) == 0
    assert capsys.readouterr().out.strip().endswith(f"{good}-a")
    # the report: anonymous summary without names, private report with them
    from lab import cli
    assert cli.main(["sweep-report"]) == 0
    public = (records.data_root() / "sweep" / "summary.md").read_text()
    private = (records.data_root() / "private" / "sweep-report.md").read_text()
    assert f"| {bad}-b | utility | failed |" in public and "host failure" in public
    assert f"| {good}-a | clean eq |" in public
    assert "Selftest" not in public and "Selftest B04" in private
    assert catalogue.check() == []
