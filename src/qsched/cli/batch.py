"""qsched-batch: run every algorithm in `batch.algorithms` on one workload, one CSV row each.

Uses SimulationConfig as the Single Source of Truth (SSOT), loading
all parameters from YAML/JSON and ensuring identical environments across all algorithms.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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


RESULT_HEADERS = [
    "run_index",
    "algorithm",
    "start_timestamp",
    "end_timestamp",
    "process_status",
    "error_message",
    "num_circuits",
    "name_circuits",
    "average_qubits",
    "name_machines",
    "name_schedule",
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
    # Auto-detected telemetry from SchedulePhase._capture (not SimulationConfig inputs;
    # kept for backward-compatible CSV reporting and analysis).
    "optional_cutting",
    "optional_cutting_policy",
    "shot_distribution",
    "machines_json",
    "batches_json",
    "workload_fingerprint",
    "machine_config",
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

    row = {
        "run_index": run_index,
        "algorithm": algorithm,
        "start_timestamp": start_time,
        "end_timestamp": end_time,
        "process_status": status,
        "error_message": error_message or "",
        "num_circuits": data.get("num_circuits", ""),
        "name_circuits": data.get("name_circuits", ""),
        "average_qubits": data.get("average_qubits", ""),
        "name_machines": json.dumps(data["name_machines"]) if "name_machines" in data else "",
        "name_schedule": data.get("name_schedule", ""),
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
        "cutting_policy": data.get("exceed_cutting_policy", ""),
        "optional_cutting": data.get("optional_cutting", False),
        "optional_cutting_policy": data.get("optional_cutting_policy", ""),
        "shot_distribution": data.get("shot_distribution", False),
        "machines_json": json.dumps(exec_summary.get("machines", "")) if exec_summary.get("machines") else "",
        "batches_json": json.dumps(exec_summary.get("batches", "")) if exec_summary.get("batches") else "",
        "workload_fingerprint": data.get("workload_fingerprint", ""),
        "machine_config": data.get("machine_config", ""),
        "seed": data.get("seed", "0"),
        "queue_policy": data.get("queue_policy", "strict"),
        "dependency_versions": json.dumps(data.get("dependency_versions", {}))
        if "dependency_versions" in data
        else "",
        "git_commit": data.get("git_commit", ""),
        "config_json": json.dumps(data["config"]) if "config" in data else "",
    }
    return row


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

    # One worker process runs the algorithms one after another
    failed_algorithms: list[str] = []
    with ProcessPoolExecutor(max_workers=1) as executor:
        for run_index, algo_name in enumerate(algorithms_to_run, start=1):
            print(f"\n[{run_index}/{len(algorithms_to_run)}] Running {algo_name}...")
            start_time = datetime.now(UTC).isoformat()
            result_data, status, error = _run_in_worker(executor, algo_name, config_dict, timeout)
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
    print(f"Config Source   : {config_path if config_path else 'configs/default_batch.yaml (auto-detected)'}")
    print(f"Algorithms ({len(algorithms)}): {', '.join(algorithms)}")
    print(f"Target Workload : {config.workload.benchmark} ({len(config.workload.jobs)} jobs)")
    print(f"Target Machines : {', '.join(config.machines)}")
    print(f"Cutting Policy  : {config.scheduling.cutting_policy}")
    print(f"Queue Policy    : {config.execution.queue_policy}")
    print(f"Random Seed     : {config.execution.seed}")
    print(f"Timeout / Algo  : {config.execution.timeout}s")
    print("====================================================================")


def _run_in_worker(
    executor: ProcessPoolExecutor, algo_name: str, config_dict: dict[str, Any], timeout: float
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Run one algorithm in the worker; return (result, "SUCCESS" or "FAILED", error).

    A timeout does not stop the worker: the run keeps going in the background and
    the next algorithm queues behind it.
    """
    future = executor.submit(_worker_task, algo_name, config_dict)
    try:
        return future.result(timeout=timeout), "SUCCESS", None
    except TimeoutError:
        return None, "FAILED", f"Process timeout ({timeout}s)"
    except Exception as e:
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
