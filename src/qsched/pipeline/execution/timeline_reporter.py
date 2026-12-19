"""Timeline reporter: separated presentation and logging layer for quantum execution.

Decouples console reporting from the discrete-event simulation engine, keeping
orchestrator and batch executors focused purely on scheduling logic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qsched.core.job import ExecutionResult, JobStatus

if TYPE_CHECKING:  # orchestrator imports this module
    from qsched.pipeline.execution.orchestrator import MachineState


class TimelineReporter:
    """Reports the execution timeline; this base prints nothing (high-throughput batch runs use it)."""

    def print_start(self) -> None:
        """Report execution start."""

    def print_timeline_status(
        self,
        now: float,
        results: dict[str, ExecutionResult],
        machine_states: dict[str, MachineState],
    ) -> None:
        """Report the current timeline status."""

    def print_dispatch(
        self,
        machine_name: str,
        job_ids: tuple[str, ...],
        shots: int,
        is_cut: bool = False,
    ) -> None:
        """Report a batch dispatch."""

    def print_completion(
        self,
        job_name: str,
        execution_time: float,
        fidelity: float | None,
    ) -> None:
        """Report a completed job."""


class ConsoleTimelineReporter(TimelineReporter):
    """Standard console timeline reporter providing human-readable formatted cards."""

    def print_start(self) -> None:
        """Print execution start banner."""
        print("\n=== Quantum Execution Started ===")

    def print_timeline_status(
        self,
        now: float,
        results: dict[str, ExecutionResult],
        machine_states: dict[str, MachineState],
    ) -> None:
        """Print current execution timeline status card."""
        if not any(r.status in {JobStatus.PENDING, JobStatus.RUNNING} for r in results.values()):
            return

        print(f"\n┌─ Time: {now:.3f}s ─────────────────────────────────────")
        if pending := [name for name, r in results.items() if r.status == JobStatus.PENDING]:
            print(f"│ Queue    : {', '.join(pending)}")

        for machine_name, state in machine_states.items():
            if state.busy and state.active:
                print(f"│ Running  : {machine_name:<15} → {', '.join(state.active)}")

        print("└" + "─" * 50)

    def print_dispatch(
        self,
        machine_name: str,
        job_ids: tuple[str, ...],
        shots: int,
        is_cut: bool = False,
    ) -> None:
        """Print batch dispatch notice."""
        cut_suffix = " (cut subcircuits)" if is_cut else ""
        print(f"│ Dispatch : {machine_name:<15} → {', '.join(job_ids)} ({shots} shots{cut_suffix})")

    def print_completion(
        self,
        job_name: str,
        execution_time: float,
        fidelity: float | None,
    ) -> None:
        """Print job completion notice with duration and fidelity."""
        fid_str = f"{fidelity:.4f}" if fidelity is not None else "subcircuit"
        print(f"│ Complete : {job_name:<15} (duration: {execution_time:.3f}s, fidelity: {fid_str})")
