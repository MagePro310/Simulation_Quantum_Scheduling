"""Metric definitions and numeric calculation helpers for simulation analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass

# One row of a batch results CSV (cli/batch.py writes it), as csv.DictReader reads it
type ResultRow = dict[str, str]


@dataclass(frozen=True)
class Metric:
    """A metric the comparison report and charts show, read from the CSV column `field`."""

    field: str
    label: str
    description: str
    unit: str
    lower_is_better: bool


COMPARISON_METRICS: list[Metric] = [
    Metric(
        field="schedule_latency",
        label="Schedule Latency",
        description="Wall-clock scheduling decision time, without subexperiment generation (s)",
        unit="Seconds (s)",
        lower_is_better=True,
    ),
    Metric(
        field="cutting_time",
        label="Cutting Time",
        description="Wall-clock time generating subcircuits and QPD subexperiments (s)",
        unit="Seconds (s)",
        lower_is_better=True,
    ),
    Metric(
        field="makespan",
        label="Makespan",
        description="Total virtual execution time (s)",
        unit="Seconds (s)",
        lower_is_better=True,
    ),
    Metric(
        field="average_turnaround_time",
        label="Avg Turnaround Time",
        description="Mean turnaround time across jobs (s)",
        unit="Seconds (s)",
        lower_is_better=True,
    ),
    Metric(
        field="average_waiting_time",
        label="Avg Waiting Time",
        description="Mean actual waiting time in queue (s)",
        unit="Seconds (s)",
        lower_is_better=True,
    ),
    Metric(
        field="average_fidelity",
        label="Avg Fidelity (Qubit-wt)",
        description="Mean quantum circuit fidelity weighted by circuit qubits",
        unit="Score (0-1)",
        lower_is_better=False,
    ),
    Metric(
        field="cluster_qubit_utilization",
        label="Cluster Qubit Utilization",
        description="Qubit space-time allocation over total cluster capacity * makespan",
        unit="Ratio (0-1)",
        lower_is_better=False,
    ),
    Metric(
        field="total_cutting_overhead",
        label="Cutting Overhead",
        description="Total sampling overhead incurred from circuit cutting",
        unit="Sampling factor",
        lower_is_better=True,
    ),
    Metric(
        field="crosstalk_exposure",
        label="Crosstalk Exposure",
        description="Share of executed two-qubit gates running next to a simultaneous neighbouring one",
        unit="Ratio (0-1)",
        lower_is_better=True,
    ),
]


def _load_json(value: str) -> object:
    """A JSON column of the CSV, decoded; None if it is empty or malformed."""
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def parse_machines_json(value: str) -> dict[str, dict[str, object]]:
    """The `machines_json` column: machine name -> its record ({} if empty or malformed)."""
    data = _load_json(value)
    if not isinstance(data, dict):
        return {}
    return {str(name): record for name, record in data.items() if isinstance(record, dict)}


def parse_batches_json(value: str) -> list[dict[str, object]]:
    """The `batches_json` column: one record per batch ([] if empty or malformed)."""
    data = _load_json(value)
    if not isinstance(data, list):
        return []
    return [batch for batch in data if isinstance(batch, dict)]


def safe_float(value: object) -> float | None:
    """A CSV or JSON value as a float; None if it is empty, missing or not a number."""
    if not isinstance(value, (str, int, float)) or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def safe_int(value: object) -> int | None:
    """A CSV or JSON value as an int; None if it is empty, missing or not an integer."""
    if not isinstance(value, (str, int, float)) or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def format_value_for_display(val: float | None) -> str:
    """Format floating point numbers cleanly for chart labels and report tables."""
    if val is None:
        return "N/A"
    if val == 0:
        return "0.0"
    abs_val = abs(val)
    if abs_val >= 100:
        return f"{val:.1f}"
    if abs_val >= 1:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    if abs_val >= 0.001:
        return f"{val:.5f}".rstrip("0").rstrip(".")
    return f"{val:.3e}"


def calculate_difference(
    algo_val: float | None, baseline_val: float | None
) -> tuple[float | None, str]:
    """Calculate absolute difference: algo_val - baseline_val."""
    if algo_val is None or baseline_val is None:
        return (None, "N/A")
    diff = algo_val - baseline_val
    sign = "+" if diff > 0 else ""
    return (diff, f"{sign}{format_value_for_display(diff)}")


def calculate_percentage_difference(
    algo_val: float | None, baseline_val: float | None
) -> str:
    """Calculate percentage difference relative to baseline: ((algo - baseline) / baseline) * 100."""
    if algo_val is None or baseline_val is None:
        return "N/A"
    if baseline_val == 0:
        if algo_val == 0:
            return "0.0%"
        return "+inf%" if algo_val > 0 else "-inf%"

    pct_diff = ((algo_val - baseline_val) / abs(baseline_val)) * 100.0
    sign = "+" if pct_diff > 0 else ""
    return f"{sign}{pct_diff:.2f}%"
