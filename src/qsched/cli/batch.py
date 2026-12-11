"""qsched-batch: run every algorithm in `batch.algorithms` on one workload, one CSV row each.

Uses SimulationConfig as the Single Source of Truth (SSOT), loading
all parameters from YAML/JSON and ensuring identical environments across all algorithms.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Literal

from qsched.core.simulation_config import SimulationConfig
from qsched.log import add_quiet_option, apply_quiet_option
from qsched.paths import PROJECT_ROOT


def get_batch_timestamp() -> str:
    """Return current UTC timestamp with microseconds."""
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")


def _worker_task(algo_name: str, config: dict[str, Any]) -> dict[str, Any]:
    """Execute algorithm pipeline inside the batch worker process with config."""
    from qsched.pipeline.runner import run_pipeline

    return run_pipeline(algorithm=algo_name, config=config)


# What one algorithm's run gives the batch: (result, "SUCCESS" or "FAILED", error)
type WorkerOutcome = tuple[dict[str, Any] | None, str, str | None]
type Worker = Callable[[str, dict[str, Any]], dict[str, Any]]


RESULT_HEADERS = [
    "run_index",
    "algorithm",
    "start_timestamp",
    "end_timestamp",
    "process_status",
    "error_message",
    "num_jobs",
    "benchmark",
    "average_qubits",
    "name_machines",
    "schedule_latency",
    "cutting_time",
    "setup_time",
    "makespan",
    "average_turnaround_time",
    "average_waiting_time",
    "average_fidelity",
    "cluster_qubit_utilization",
    "total_cutting_overhead",
    "crosstalk_exposure",
    "succeeded_jobs",
    "failed_jobs",
    "blocked_jobs",
    "rejected_jobs",
    "cutting_policy",
    # Auto-detected telemetry from SchedulePhase._capture, not SimulationConfig inputs
    # (optional_cutting_policy is "algorithm_defined" when an algorithm cut, else empty).
    "optional_cutting",
    "optional_cutting_policy",
    "shot_distribution",
    "machines_json",
    "batches_json",
    "workload_fingerprint",
    "seed",
    "queue_policy",
    "dependency_versions",
    "git_commit",
    "config_json",
]


def create_csv_with_header(csv_path: Path) -> None:
    """Create CSV file with header row for batch results."""
    headers = RESULT_HEADERS

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()


def append_result_row(
    csv_path: Path,
    run_index: int,
    algorithm: str,
    start_time: str,
    end_time: str,
    status: str,
    error_message: str | None,
    result_data: dict[str, Any] | None,
) -> None:
    """Append one result row to the CSV file using direct fallbacks."""
    row = build_result_row(run_index, algorithm, start_time, end_time, status, error_message, result_data)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


def build_result_row(
    run_index: int,
    algorithm: str,
    start_time: str,
    end_time: str,
    status: str,
    error_message: str | None,
    result_data: dict[str, Any] | None,
) -> dict[str, object]:
    """One CSV row (keys in RESULT_HEADERS order) from a serialized pipeline result."""
    data = result_data or {}
    exec_summary = data.get("execution_summary") or {}

    return {
        "run_index": run_index,
        "algorithm": algorithm,
        "start_timestamp": start_time,
        "end_timestamp": end_time,
        "process_status": status,
        "error_message": error_message or "",
        "num_jobs": data.get("num_jobs", ""),
        "benchmark": data.get("benchmark", ""),
        "average_qubits": data.get("average_qubits", ""),
        "name_machines": json.dumps(data["name_machines"]) if "name_machines" in data else "",
        "schedule_latency": data.get("schedule_latency", ""),
        "cutting_time": data.get("cutting_time", ""),
        "setup_time": data.get("setup_time", ""),
        "makespan": exec_summary.get("makespan", ""),
        "average_turnaround_time": exec_summary.get("average_turnaround_time", ""),
        "average_waiting_time": exec_summary.get("average_waiting_time", ""),
        "average_fidelity": exec_summary.get("average_fidelity", ""),
        "cluster_qubit_utilization": exec_summary.get("cluster_qubit_utilization", ""),
        "total_cutting_overhead": exec_summary.get("total_cutting_overhead", ""),
        "crosstalk_exposure": exec_summary.get("crosstalk_exposure", ""),
        "succeeded_jobs": exec_summary.get("succeeded_jobs", ""),
        "failed_jobs": exec_summary.get("failed_jobs", ""),
        "blocked_jobs": exec_summary.get("blocked_jobs", ""),
        "rejected_jobs": exec_summary.get("rejected_jobs", ""),
        "cutting_policy": data.get("cutting_policy", ""),
        "optional_cutting": data.get("optional_cutting", False),
        "optional_cutting_policy": data.get("optional_cutting_policy", ""),
        "shot_distribution": data.get("shot_distribution", False),
        "machines_json": json.dumps(exec_summary.get("machines", "")) if exec_summary.get("machines") else "",
        "batches_json": json.dumps(exec_summary.get("batches", "")) if exec_summary.get("batches") else "",
        "workload_fingerprint": data.get("workload_fingerprint", ""),
        "seed": data.get("seed", "0"),
        "queue_policy": data.get("queue_policy", "strict"),
        "dependency_versions": json.dumps(data.get("dependency_versions", {}))
        if "dependency_versions" in data
        else "",
        "git_commit": data.get("git_commit", ""),
        "config_json": json.dumps(data["config"]) if "config" in data else "",
    }


def main() -> int:
    """Run every algorithm of `batch.algorithms` in turn and write one CSV row each.

    Returns 1 if any algorithm failed or timed out, else 0.
    """
    parser = argparse.ArgumentParser(
        description="Sequential batch runner for quantum scheduling algorithms"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML/JSON simulation config file (default: configs/default_batch.yaml if present)",
    )
    add_quiet_option(parser)
    args = parser.parse_args()
    apply_quiet_option(args)

    config = SimulationConfig.resolve(args.config)
    config_dict = config.to_dict()
    algorithms_to_run = config.batch.algorithms
    timeout = config.execution.timeout

    results_dir = PROJECT_ROOT / config.batch.output_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    _print_header(config, args.config)

    csv_path = results_dir / f"{get_batch_timestamp()}.csv"
    print(f"\nCreating batch results file: {csv_path}")
    create_csv_with_header(csv_path)

    # Each algorithm runs in a process of its own, killed if it outlasts the timeout
    failed_algorithms: list[str] = []
    for run_index, algo_name in enumerate(algorithms_to_run, start=1):
        print(f"\n[{run_index}/{len(algorithms_to_run)}] Running {algo_name}...")
        start_time = datetime.now(UTC).isoformat()
        result_data, status, error = _run_in_worker(algo_name, config_dict, timeout)
        end_time = datetime.now(UTC).isoformat()

        print(f"  Status: {status}")
        if error:
            failed_algorithms.append(algo_name)
            print(f"  Error: {error}")

        append_result_row(
            csv_path, run_index, algo_name, start_time, end_time, status, error,
            result_data if status == "SUCCESS" else None,
        )
        print("  Result appended to CSV")

    print(f"\nBatch complete. Results saved to: {csv_path}")
    if config.batch.auto_compare and csv_path.exists():
        _write_comparison_report(csv_path)

    if failed_algorithms:
        print(f"\nFailed algorithms: {', '.join(failed_algorithms)}", file=sys.stderr)
        return 1
    return 0


def _print_header(config: SimulationConfig, config_path: Path | None) -> None:
    """Print what this batch will run."""
    algorithms = config.batch.algorithms
    print("====================================================================")
    print("             QUANTUM SCHEDULING BATCH SIMULATION RUNNER             ")
    print("====================================================================")
    print(f"Config Source   : {config_path or 'configs/default_batch.yaml (auto-detected)'}")
    print(f"Algorithms ({len(algorithms)}): {', '.join(algorithms)}")
    print(f"Target Workload : {config.workload.benchmark} ({len(config.workload.jobs)} jobs)")
    print(f"Target Machines : {', '.join(config.machines)}")
    print(f"Cutting Policy  : {config.scheduling.cutting_policy}")
    print(f"Queue Policy    : {config.execution.queue_policy}")
    print(f"Random Seed     : {config.execution.seed}")
    print(f"Timeout / Algo  : {config.execution.timeout}s")
    print("====================================================================")


def _run_in_worker(
    algo_name: str,
    config_dict: dict[str, Any],
    timeout: float,
    *,
    worker: Worker = _worker_task,
    context: Literal["fork", "spawn", "forkserver"] | None = None,
) -> WorkerOutcome:
    """Run one algorithm in a fresh process; kill it if it outlasts `timeout` seconds.

    A process per algorithm means a run that times out or crashes (Aer can segfault)
    cannot hold up or break the algorithms after it, and each one's timeout clock
    covers only its own run. `worker` and `context` (a multiprocessing start method;
    None for the platform default, fork on Linux) are there for the tests.
    """
    ctx = multiprocessing.get_context(context)
    receiver, sender = ctx.Pipe(duplex=False)
    # Not a daemon: the run may start processes of its own (Qiskit's parallel transpile)
    process = ctx.Process(target=_worker_main, args=(sender, worker, algo_name, config_dict))
    process.start()
    sender.close()  # the child now holds the only sending end, so its exit closes the pipe
    try:
        if not receiver.poll(timeout):
            return None, "FAILED", f"Process timeout ({timeout}s)"
        try:
            outcome: WorkerOutcome = receiver.recv()
        except EOFError:  # the process ended without sending anything
            process.join()
            return None, "FAILED", f"Worker process died (exit code {process.exitcode})"
        return outcome
    finally:
        receiver.close()
        if process.is_alive():
            process.kill()
        process.join()


def _worker_main(sender: Connection, worker: Worker, algo_name: str, config_dict: dict[str, Any]) -> None:
    """Entry point of the worker process: run the algorithm and send back its outcome."""
    try:
        sender.send(_call_worker(worker, algo_name, config_dict))
    finally:
        sender.close()


def _call_worker(worker: Worker, algo_name: str, config_dict: dict[str, Any]) -> WorkerOutcome:
    """Run `worker` in this process, recording an exception as a FAILED outcome."""
    try:
        return worker(algo_name, config_dict), "SUCCESS", None
    except Exception as e:  # any failure of one algorithm becomes its row, not the batch's end
        return None, "FAILED", f"Exception: {str(e)[:500]}"


def _write_comparison_report(csv_path: Path) -> None:
    """Build the comparison report and charts next to the CSV (batch.auto_compare)."""
    print("\n" + "=" * 68)
    print("  Auto-generating comparison report and charts...")
    print("=" * 68)
    try:
        from qsched.analysis.report_generator import run_comparison

        analysis_dir = run_comparison(csv_path)
        print(f"\nReport generated at: {analysis_dir / 'comparison_report.md'}")
    except Exception as e:
        print(f"Warning: Could not auto-generate comparison report: {e}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
