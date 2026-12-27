"""The console scripts, run in-process: qsched-run, qsched-batch and qsched-compare."""

import csv
import json
import os
import sys
import time

import pytest
import yaml

from qsched.cli import batch, compare, simulate
from qsched.log import set_level
from qsched.paths import DEFAULT_CONFIG_PATH


@pytest.fixture(autouse=True)
def restore_log_level():
    """--quiet lowers the package logger for the whole process; undo it after each test."""
    yield
    set_level("INFO")


def _main(monkeypatch, module, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    return module.main()


def _run_in_this_process(algo_name, config_dict, timeout):
    """Stands in for qsched-batch's worker process: forking a test process that may hold torch's threads is unsafe."""
    return batch._call_worker(batch._worker_task, algo_name, config_dict)


def _batch_config(tmp_path, algorithms) -> str:
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    config["batch"].update(algorithms=algorithms, output_dir=str(tmp_path), auto_compare=True)
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


def test_run_lists_the_registered_algorithms(monkeypatch, capsys):
    assert _main(monkeypatch, simulate, "--list") == 0
    out = capsys.readouterr().out
    assert "  - FFD" in out and "  - QGroup" in out


def test_run_writes_the_json_result_and_quiet_hides_only_progress(monkeypatch, capsys, tmp_path):
    out_json, chart = tmp_path / "ffd.json", str(tmp_path / "ffd.png")
    assert _main(monkeypatch, simulate, "-a", "FFD", "--json-output", str(out_json), "--gantt-output", chart) == 0
    normal = capsys.readouterr().out
    assert json.loads(out_json.read_text())["algorithm"] == "FFD"

    assert _main(monkeypatch, simulate, "-a", "FFD", "--quiet", "--gantt-output", chart) == 0
    quiet = capsys.readouterr().out
    assert "Created circuit jobs" in normal and "Created circuit jobs" not in quiet
    assert "[Circuit Cutting Tool]" in normal and "[Circuit Cutting Tool]" not in quiet
    assert "Virtual Makespan" in quiet  # the result report is still printed


def test_run_raises_on_an_unknown_algorithm(monkeypatch):
    with pytest.raises(KeyError, match="NoSuchAlgorithm"):
        _main(monkeypatch, simulate, "-a", "NoSuchAlgorithm")


def test_batch_writes_a_row_per_algorithm_and_compare_rebuilds_the_report(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "_run_in_worker", _run_in_this_process)
    assert _main(monkeypatch, batch, "--config", _batch_config(tmp_path, ["FFD", "LPT"]), "--quiet") == 0

    [csv_path] = tmp_path.glob("*.csv")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["algorithm"] for row in rows] == ["FFD", "LPT"]
    assert all(row["process_status"] == "SUCCESS" for row in rows)
    assert all(float(row["makespan"]) > 0 for row in rows)
    [analysis] = tmp_path.glob("analysis_*")
    assert (analysis / "comparison_report.md").is_file()

    assert _main(monkeypatch, compare, str(csv_path), "--quiet") == 0


def test_batch_exits_1_when_an_algorithm_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "_run_in_worker", _run_in_this_process)
    assert _main(monkeypatch, batch, "--config", _batch_config(tmp_path, ["FFD", "NoSuchAlgorithm"]), "--quiet") == 1
    [csv_path] = tmp_path.glob("*.csv")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        statuses = {row["algorithm"]: row["process_status"] for row in csv.DictReader(handle)}
    assert statuses == {"FFD": "SUCCESS", "NoSuchAlgorithm": "FAILED"}


# Workers for the batch's process tests: module-level, since a spawned process imports them
def _hang(algo_name, config):
    with open(config["pid_file"], "w") as f:
        f.write(str(os.getpid()))
    time.sleep(120)
    return {}


def _crash(algo_name, config):
    os._exit(3)


def _echo(algo_name, config):
    return {"algorithm": algo_name}


def test_batch_kills_an_algorithm_that_times_out(tmp_path):
    pid_file = tmp_path / "pid"
    started = time.monotonic()
    outcome = batch._run_in_worker("Slow", {"pid_file": str(pid_file)}, 30, worker=_hang, context="spawn")

    assert outcome == (None, "FAILED", "Process timeout (30s)")
    assert time.monotonic() - started < 60
    with pytest.raises(ProcessLookupError):  # killed and reaped, not left running
        os.kill(int(pid_file.read_text()), 0)


def test_batch_records_a_worker_that_dies_and_runs_the_next_one(tmp_path):
    assert batch._run_in_worker("Crash", {}, 60, worker=_crash, context="spawn") == (
        None, "FAILED", "Worker process died (exit code 3)"
    )
    assert batch._run_in_worker("Next", {}, 60, worker=_echo, context="spawn") == (
        {"algorithm": "Next"}, "SUCCESS", None
    )


def test_compare_raises_on_a_missing_file(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        _main(monkeypatch, compare, str(tmp_path / "missing.csv"))


def test_gantt_chart_is_drawn_only_when_asked(tmp_path):
    """draw_gantt=False (what run_one.py does without --gantt) skips the chart and its file."""
    from qsched.core.simulation_config import SimulationConfig, WorkloadConfig
    from qsched.pipeline.runner import run_pipeline

    config = SimulationConfig(
        workload=WorkloadConfig(benchmark="ghz", jobs={"j1": {"qubits": 2, "shots": 64}}),
        machines=["FakeBelemV2"],
    )
    skipped, drawn = tmp_path / "skipped.png", tmp_path / "drawn.png"
    without = run_pipeline("FFD", config=config, gantt_output_path=skipped, draw_gantt=False)
    with_chart = run_pipeline("FFD", config=config, gantt_output_path=drawn)

    assert not skipped.exists()
    assert drawn.exists()
    assert without["execution_summary"] == with_chart["execution_summary"]  # the chart changes no result


def test_running_the_pipeline_does_not_import_matplotlib():
    """matplotlib is loaded only to draw a chart (it adds about 0.4 s to every run)."""
    import subprocess

    code = "import sys, qsched.pipeline.runner; sys.exit('matplotlib' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
