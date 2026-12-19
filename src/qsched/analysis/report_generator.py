"""Markdown report generation and batch results comparison orchestrator."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TextIO

from qsched.analysis.chart_generator import generate_charts
from qsched.analysis.metrics import (
    COMPARISON_METRICS,
    ResultRow,
    calculate_difference,
    calculate_percentage_difference,
    format_value_for_display,
    parse_batches_json,
    parse_machines_json,
    safe_float,
    safe_int,
)
from qsched.log import get_logger
from qsched.paths import PROJECT_ROOT

logger = get_logger(__name__)


def load_batch_results(csv_path: Path) -> list[ResultRow]:
    """Load all result rows from the batch CSV file."""
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_compatibility(results: list[ResultRow]) -> tuple[bool, list[str]]:
    """Check if results are compatible for comparison."""
    warnings: list[str] = []
    if len(results) < 2:
        warnings.append("Less than 2 results found in CSV")
        return (True, warnings)

    successful = [r for r in results if r.get("process_status") == "SUCCESS"]
    checks = [
        ("workload_fingerprint", lambda vals: f"Different workload fingerprints detected: {vals}"),
        ("name_machines", lambda _vals: "Different machine configurations detected"),
        ("seed", lambda vals: f"Different seeds used: {vals}"),
        ("queue_policy", lambda vals: f"Different queue policies used: {vals}"),
        ("cutting_policy", lambda vals: f"Different cutting policies used: {vals}"),
    ]
    for field, msg_fn in checks:
        values = {r.get(field, "") for r in successful}
        if len(values) > 1:
            warnings.append(msg_fn(values))

    return (not warnings, warnings)


def _write_execution_status(f: TextIO, results: list[ResultRow], warnings: list[str]) -> None:
    if warnings:
        f.write("## ⚠️ Compatibility Warnings\n\n")
        f.writelines(f"- {warning}\n" for warning in warnings)
        f.write("\n")

    f.write("## Execution Status\n\n")
    f.write("| Algorithm | Status | Error |\n")
    f.write("|-----------|--------|-------|\n")
    for result in results:
        algo = result.get("algorithm", "Unknown")
        status = result.get("process_status", "UNKNOWN")
        # A traceback's last line is "<Error>: <message>"; the table keeps one line per row
        error = next((line for line in reversed((result.get("error_message") or "").splitlines()) if line.strip()), "")
        status_icon = "✅" if status == "SUCCESS" else "❌"
        f.write(f"| {algo} | {status_icon} {status} | {error[:100]} |\n")
    f.write("\n")


def _write_workload_and_cutting(
    f: TextIO,
    algorithm_names: list[str],
    results_by_algo: dict[str, ResultRow],
    baseline_algo: str,
) -> None:
    baseline_result = results_by_algo[baseline_algo]
    f.write("## Workload and Configuration\n\n")
    f.write(
        f"- **Jobs**: {baseline_result.get('num_jobs', 'N/A')} ({baseline_result.get('benchmark', 'N/A')})\n"
    )
    f.write(f"- **Average Qubits**: {baseline_result.get('average_qubits', 'N/A')}\n")
    f.write(f"- **Machines**: {baseline_result.get('name_machines', 'N/A')}\n")
    f.write(f"- **Queue / Backfill Policy**: {baseline_result.get('queue_policy', 'N/A')}\n")
    f.write(f"- **Baseline Algorithm**: {baseline_algo}\n\n")

    f.write("### Circuit Cutting Configurations\n\n")
    f.write("| Algorithm | Mandatory Cut (Exceed) | Algorithm-Triggered Cut |\n")
    f.write("|-----------|------------------------|-----------------------|\n")
    for algo in algorithm_names:
        res = results_by_algo[algo]
        if res.get("process_status") != "SUCCESS":
            continue
        cutting_policy = res.get("cutting_policy") or "greedy"
        is_opt = str(res.get("optional_cutting", "False")).lower() in ("true", "1")
        opt_p = res.get("optional_cutting_policy", "")
        opt_s = f"Yes ({opt_p})" if is_opt else "No (mandatory only)"
        f.write(f"| {algo} | {cutting_policy} | {opt_s} |\n")
    f.write("\n")


def _write_latency_section(
    f: TextIO,
    algorithm_names: list[str],
    results_by_algo: dict[str, ResultRow],
    baseline_algo: str,
) -> None:
    f.write("## Scheduling Latency (wall-clock)\n\n")
    f.write("| Algorithm | Latency (s) | Difference from baseline |\n")
    f.write("|-----------|-------------|-------------------------|\n")
    baseline_latency = safe_float(results_by_algo[baseline_algo].get("schedule_latency"))

    for algo in algorithm_names:
        result = results_by_algo[algo]
        if result.get("process_status") != "SUCCESS":
            continue
        latency = safe_float(result.get("schedule_latency"))
        if algo == baseline_algo:
            f.write(f"| {algo} | {format_value_for_display(latency)} | baseline |\n")
        else:
            _, diff_str = calculate_difference(latency, baseline_latency)
            f.write(f"| {algo} | {format_value_for_display(latency)} | {diff_str} |\n")
    f.write("\n")


def _write_metrics_table(
    f: TextIO,
    algorithm_names: list[str],
    results_by_algo: dict[str, ResultRow],
    baseline_algo: str,
) -> None:
    baseline_result = results_by_algo[baseline_algo]
    f.write("## Execution Summary Metrics\n\n")
    f.write("All times in seconds (virtual execution time) unless specified otherwise.\n\n")
    f.write("| Metric | " + " | ".join(algorithm_names) + " |\n")
    f.write("|" + "|".join(["--------"] * (len(algorithm_names) + 1)) + "|\n")

    for metric_info in COMPARISON_METRICS:
        field = metric_info.field
        row_values = [metric_info.label]
        for algo in algorithm_names:
            result = results_by_algo[algo]
            if result.get("process_status") != "SUCCESS":
                row_values.append("N/A")
                continue
            val = safe_float(result.get(field))
            if val is None:
                row_values.append("N/A")
            elif algo == baseline_algo:
                row_values.append(format_value_for_display(val))
            else:
                baseline_val = safe_float(baseline_result.get(field))
                _, diff_str = calculate_difference(val, baseline_val)
                pct_str = calculate_percentage_difference(val, baseline_val)
                row_values.append(f"{format_value_for_display(val)} ({diff_str}, {pct_str})")
        f.write("| " + " | ".join(row_values) + " |\n")

    f.write("\n**Metric Definitions:**\n\n")
    for metric_info in COMPARISON_METRICS:
        f.write(f"- **{metric_info.label}**: {metric_info.description}\n")
    f.write("\n**Note**: Values in parentheses show (difference from baseline, % change)\n\n")


def _write_job_outcomes(
    f: TextIO,
    algorithm_names: list[str],
    results_by_algo: dict[str, ResultRow],
) -> None:
    f.write("## Job Outcomes\n\n")
    f.write("| Algorithm | Succeeded | Failed | Blocked | Total |\n")
    f.write("|-----------|-----------|--------|---------|-------|\n")
    for algo in algorithm_names:
        result = results_by_algo[algo]
        if result.get("process_status") != "SUCCESS":
            f.write(f"| {algo} | N/A | N/A | N/A | N/A |\n")
            continue
        succeeded = safe_int(result.get("succeeded_jobs")) or 0
        failed = safe_int(result.get("failed_jobs")) or 0
        blocked = safe_int(result.get("blocked_jobs")) or 0
        f.write(f"| {algo} | {succeeded} | {failed} | {blocked} | {succeeded + failed + blocked} |\n")
    f.write("\n")


def _write_machine_utilization(
    f: TextIO,
    algorithm_names: list[str],
    results_by_algo: dict[str, ResultRow],
) -> None:
    f.write("## Machine Utilization\n\n")
    all_machines_data = {
        algo: parse_machines_json(results_by_algo[algo].get("machines_json", ""))
        for algo in algorithm_names
        if results_by_algo[algo].get("process_status") == "SUCCESS"
    }
    if not all_machines_data:
        f.write("No machine utilization data available.\n\n")
        return

    all_machine_names = sorted({name for machines in all_machines_data.values() for name in machines})
    header_cols = (
        ["Machine"]
        + [f"{algo} Util" for algo in algorithm_names]
        + [f"{algo} Busy Time" for algo in algorithm_names]
    )
    f.write("| " + " | ".join(header_cols) + " |\n")
    f.write("|" + "|".join(["---"] * len(header_cols)) + "|\n")

    for machine_name in all_machine_names:
        row = [machine_name]
        for algo in algorithm_names:
            util = safe_float(all_machines_data.get(algo, {}).get(machine_name, {}).get("utilization"))
            row.append(f"{util:.4f}" if util is not None else "N/A")
        for algo in algorithm_names:
            busy = safe_float(all_machines_data.get(algo, {}).get(machine_name, {}).get("busy_time"))
            row.append(f"{busy:.2f}s" if busy is not None else "N/A")
        f.write("| " + " | ".join(row) + " |\n")

    f.write("\n**Note**: Utilization measures logical qubit allocation over capacity * makespan.\n\n")


def _write_batch_records(
    f: TextIO,
    algorithm_names: list[str],
    results_by_algo: dict[str, ResultRow],
) -> None:
    f.write("## Batch Execution Records\n\n")
    for algo in algorithm_names:
        result = results_by_algo[algo]
        if result.get("process_status") != "SUCCESS":
            continue
        batches = parse_batches_json(result.get("batches_json", ""))
        f.write(f"### {algo} Batches\n\n")
        if not batches:
            f.write("No batch data available.\n\n")
            continue

        f.write(f"Total batches: {len(batches)}\n\n")
        f.write("| Batch | Machine | Jobs | Shots | Start | End | Duration | Status |\n")
        f.write("|-------|---------|------|-------|-------|-----|----------|--------|\n")
        for batch in batches[:20]:
            jobs = batch.get("job_ids", [])
            job_count = len(jobs) if isinstance(jobs, list) else "?"
            start = safe_float(batch.get("start_time"))
            end = safe_float(batch.get("end_time"))
            duration = f"{end - start:.2f}s" if start is not None and end is not None else "N/A"
            start_s = f"{start:.2f}s" if start is not None else "N/A"
            end_s = f"{end:.2f}s" if end is not None else "N/A"
            f.write(
                f"| {batch.get('batch_id', '?')} | {batch.get('machine_name', '?')} | {job_count} "
                f"| {batch.get('shots', '?')} | {start_s} | {end_s} | {duration} | {batch.get('status', '?')} |\n"
            )
        if len(batches) > 20:
            f.write(f"\n*Showing first 20 of {len(batches)} batches*\n")
        f.write("\n")


def _write_visualizations(f: TextIO) -> None:
    f.write("## Visualizations\n\n")
    f.write("### Overview Metrics Comparison\n\n")
    f.write("![Metrics Overview](metrics_comparison.png)\n\n")
    f.write("### Individual Metric Comparisons\n\n")
    for metric_info in COMPARISON_METRICS:
        f.write(f"#### {metric_info.label}\n\n")
        f.write(f"![{metric_info.label}]({metric_info.field}.png)\n\n")
    f.write("### Job Outcomes\n\n")
    f.write("![Job Outcomes](job_outcomes.png)\n\n")
    f.write("### Machine Utilization\n\n")
    f.write("![Machine Utilization](machine_utilization.png)\n\n")


def generate_markdown_report(
    results: list[ResultRow],
    output_path: Path,
    warnings: list[str],
) -> None:
    """Generate a Markdown report comparing algorithm results."""
    results_by_algo = {result.get("algorithm", "Unknown"): result for result in results}
    algorithm_names = list(results_by_algo.keys())
    successful_algos = [
        algo for algo in algorithm_names if results_by_algo[algo].get("process_status") == "SUCCESS"
    ]
    baseline_algo = successful_algos[0] if successful_algos else algorithm_names[0]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Quantum Scheduling Batch Results Comparison\n\n")
        _write_execution_status(f, results, warnings)

        if len(successful_algos) < 2:
            f.write(f"**⚠️ Need at least 2 successful runs for comparison (found {len(successful_algos)})**\n\n")
            return

        _write_workload_and_cutting(f, algorithm_names, results_by_algo, baseline_algo)
        _write_latency_section(f, algorithm_names, results_by_algo, baseline_algo)
        _write_metrics_table(f, algorithm_names, results_by_algo, baseline_algo)
        _write_job_outcomes(f, algorithm_names, results_by_algo)
        _write_machine_utilization(f, algorithm_names, results_by_algo)
        _write_batch_records(f, algorithm_names, results_by_algo)
        _write_visualizations(f)


def run_comparison(csv_path: Path | str, allow_incompatible: bool = False) -> Path:
    """Run batch results comparison, generating markdown report and charts.

    Raises:
        ValueError: If rows come from different setups and allow_incompatible is False.
    """
    csv_file = Path(csv_path).expanduser()
    if not csv_file.is_absolute() and not csv_file.exists():
        csv_file = PROJECT_ROOT / csv_file
    csv_file = csv_file.resolve()

    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    analysis_dir = csv_file.parent / f"analysis_{csv_file.stem}"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading results from: %s", csv_file)
    results = load_batch_results(csv_file)
    logger.info("  Loaded %d result rows", len(results))

    is_compatible, warnings = check_compatibility(results)
    if warnings:
        logger.warning("\nCompatibility warnings:")
        for warning in warnings:
            logger.warning("  ⚠️  %s", warning)
    if not is_compatible and not allow_incompatible:
        raise ValueError("Results come from different setups and can't be compared: " + "; ".join(warnings))

    report_path = analysis_dir / "comparison_report.md"
    logger.info("\nGenerating report: %s", report_path)
    generate_markdown_report(results, report_path, warnings)

    logger.info("Generating charts...")
    chart_paths = generate_charts(results, analysis_dir)
    for chart_path in chart_paths:
        logger.info("  Created: %s", chart_path)

    logger.info("\n✅ Analysis complete. Results in: %s", analysis_dir)
    return analysis_dir
