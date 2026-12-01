"""The run's summary metrics, computed once the event loop has finished.

Only submitted jobs count: cut subcircuits and shot shards are skipped, since their
results are folded into their parent's (reconstruction) or merged job's (shot merge).
Times are virtual seconds; utilization is qubit space-time, i.e. the qubit-seconds
used by successful batches over capacity x makespan.
"""

from qsched.core.job import ExecutionResult, JobStatus
from qsched.core.schedule_result import ExecutionSummary, MachineExecutionResult


class MetricsCalculator:
    """Fill an ExecutionSummary from the results and batch history."""

    @staticmethod
    def calculate_metrics(
        summary: ExecutionSummary,
        results: dict[str, ExecutionResult],
        machines: dict,
        now: float,
    ) -> None:
        """Write every summary metric; `now` (the loop's final time) is the makespan."""
        summary.makespan = now
        submitted = [r for r in results.values() if _is_submitted_job(r)]

        summary.succeeded_jobs = sum(1 for r in submitted if r.status == JobStatus.SUCCEEDED)
        summary.failed_jobs = sum(1 for r in submitted if r.status == JobStatus.FAILED)
        summary.blocked_jobs = sum(1 for r in submitted if r.status == JobStatus.BLOCKED)
        summary.total_cutting_overhead = sum(_cutting_overhead(r) for r in submitted)

        finished = [
            r for r in submitted
            if r.status == JobStatus.SUCCEEDED and r.start_time is not None and r.end_time is not None
        ]
        if finished:
            summary.average_turnaround_time = sum(_turnaround(r) for r in finished) / len(finished)
            summary.average_waiting_time = sum(_waiting(r) for r in finished) / len(finished)
            summary.average_fidelity = _qubit_weighted_fidelity(finished)

        _fill_utilization(summary, machines)
        summary.crosstalk_exposure = _crosstalk_exposure(summary.batches)

    @staticmethod
    def print_summary(summary: ExecutionSummary) -> None:
        """Print the one-line summary that ends the timeline."""
        overhead_str = f"; total cutting overhead {summary.total_cutting_overhead:g}" if summary.total_cutting_overhead > 0 else ""
        print(
            f"\nExecution completed: {summary.succeeded_jobs} succeeded, "
            f"{summary.failed_jobs} failed, "
            f"{summary.blocked_jobs} blocked; "
            f"virtual makespan {summary.makespan:.6g}s; "
            f"avg turnaround {summary.average_turnaround_time:.6g}s; "
            f"avg waiting {summary.average_waiting_time:.6g}s; "
            f"avg fidelity (qubit-wt) {summary.average_fidelity:.4f}; "
            f"cluster qubit util {summary.cluster_qubit_utilization * 100:.2f}%"
            f"{overhead_str}"
        )


def _is_submitted_job(result: ExecutionResult) -> bool:
    """A job the user submitted: neither a cut subcircuit nor a shot shard."""
    return result.job_info.parent_job is None and result.job_info.shot_parent is None


def _cutting_overhead(result: ExecutionResult) -> float:
    """The result's sampling overhead, else its job's (0 for an uncut job)."""
    if result.cutting_overhead:
        return result.cutting_overhead
    return result.job_info.cutting_overhead


def _turnaround(result: ExecutionResult) -> float:
    """Completion time minus arrival time."""
    assert result.end_time is not None  # only finished results are averaged
    return result.end_time - (result.job_info.arrival_time or 0)


def _waiting(result: ExecutionResult) -> float:
    """Turnaround minus the time the job was actually running (never negative)."""
    assert result.start_time is not None and result.end_time is not None
    running = result.execution_time if result.execution_time is not None else result.end_time - result.start_time
    return max(0.0, _turnaround(result) - running)


def _qubit_weighted_fidelity(results: list[ExecutionResult]) -> float:
    """Mean fidelity, each job weighted by its circuit width (results without one skipped)."""
    weighted_sum = 0.0
    total_qubits = 0
    for r in results:
        if r.fidelity is None:
            continue
        if r.job_info.circuit:
            qubits = r.job_info.circuit.num_qubits
        else:
            qubits = r.job_info.num_qubits or 1
        weighted_sum += qubits * r.fidelity
        total_qubits += qubits
    return weighted_sum / total_qubits if total_qubits > 0 else 0.0


def _fill_utilization(summary: ExecutionSummary, machines: dict) -> None:
    """Per-machine busy time and qubit space-time utilization, and the cluster's."""
    total_qubit_time = 0.0
    total_cluster_capacity = sum(getattr(m, "capacity", 0) for m in machines.values())

    for machine_name, machine in machines.items():
        capacity = getattr(machine, "capacity", 1) or 1
        batches = [b for b in summary.batches if b.machine_name == machine_name and b.status == JobStatus.SUCCEEDED]
        busy_time = sum(b.end_time - b.start_time for b in batches)
        qubit_time = sum(b.occupied_qubit_time for b in batches)
        total_qubit_time += qubit_time

        summary.machines[machine_name] = MachineExecutionResult(
            machine_name=machine_name,
            busy_time=busy_time,
            qubit_time=qubit_time,
            utilization=qubit_time / (capacity * summary.makespan) if (summary.makespan > 0 and capacity > 0) else 0.0,
        )

    if summary.makespan > 0 and total_cluster_capacity > 0:
        summary.cluster_qubit_utilization = total_qubit_time / (total_cluster_capacity * summary.makespan)


def _crosstalk_exposure(batches: list) -> float:
    """Share of executed two-qubit gates (shot-weighted) that ran next to a simultaneous one."""
    succeeded = [b for b in batches if b.status == JobStatus.SUCCEEDED]
    gate_runs = sum(b.shots * b.two_qubit_gates for b in succeeded)
    exposed_runs = sum(b.shots * b.crosstalk_exposed_gates for b in succeeded)
    return exposed_runs / gate_runs if gate_runs > 0 else 0.0
