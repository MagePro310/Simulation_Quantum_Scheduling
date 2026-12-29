"""Helper module providing a tool library for scheduling algorithms and pre-scheduling to cut circuits."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum

from qiskit import QuantumCircuit

from qsched.core.job import DEFAULT_SHOTS, JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.log import get_logger
from qsched.pipeline.schedule.cutting.cut_placement import CutBudgetExceeded, CutPlan
from qsched.pipeline.schedule.cutting.cutter_pipeline import CUT_TYPES, CircuitCutter, FitPlan

logger = get_logger(__name__)

# Default budget: subexperiments per subcircuit, 6^3 (three cut CNOTs)
DEFAULT_MAX_SUBEXPERIMENTS = 216


class _Unset(Enum):
    """Default of an argument left out, so the session's value applies (None is a valid value)."""

    UNSET = "unset"


_UNSET = _Unset.UNSET


@dataclass
class CuttingSession:
    """Scoped cutting configuration and timing state for one scheduling run."""

    max_subexperiments: int | None = DEFAULT_MAX_SUBEXPERIMENTS
    cut_type: str = "gate"
    cut_shots: str = "job"
    generation_seconds: float = 0.0


_ACTIVE_SESSION: ContextVar[CuttingSession | None] = ContextVar("qsched_cutting_session", default=None)


class SchedulingCutterHelper:
    """Provides tools for cutting circuits and automatically updating parameters and constraints.

    Settings (`max_subexperiments`, `cut_type`, `cut_shots`) and generation timing are normally scoped per run
    via `with SchedulingCutterHelper.session(...):` (used by `SchedulePhase`), or passed explicitly
    as keyword arguments to methods. Outside a session, class-level defaults are used.
    """

    # Reusable shared CircuitCutter instance to avoid repetitive object instantiations
    _cutter: CircuitCutter = CircuitCutter()

    # Fallback defaults when called outside `SchedulingCutterHelper.session(...)`
    max_subexperiments: int | None = DEFAULT_MAX_SUBEXPERIMENTS
    cut_type: str = "gate"

    @classmethod
    @contextmanager
    def session(
        cls,
        *,
        max_subexperiments: int | None = DEFAULT_MAX_SUBEXPERIMENTS,
        cut_type: str = "gate",
        cut_shots: str = "job",
    ) -> Iterator[CuttingSession]:
        """Run cutting operations under an isolated, scoped configuration and timer."""
        state = CuttingSession(max_subexperiments=max_subexperiments, cut_type=cut_type, cut_shots=cut_shots)
        token = _ACTIVE_SESSION.set(state)
        try:
            yield state
        finally:
            _ACTIVE_SESSION.reset(token)

    @classmethod
    def _current_max_subexperiments(cls, override: int | _Unset | None = _UNSET) -> int | None:
        if override is not _UNSET:
            return override
        active = _ACTIVE_SESSION.get()
        return active.max_subexperiments if active is not None else cls.max_subexperiments

    @classmethod
    def _current_cut_type(cls, override: str | _Unset = _UNSET) -> str:
        if override is not _UNSET:
            return override
        active = _ACTIVE_SESSION.get()
        return active.cut_type if active is not None else cls.cut_type

    @classmethod
    def subexperiment_shots(cls, shots: int | None, variance_factor: float) -> int:
        """Shots of each subexperiment of a cut job that asked for `shots` (scheduling.cut_shots).

        'job': the same. 'gamma': x `variance_factor`, the sum of the squared QPD coefficients
        (`CutPlan`, `CuttingContext`), rounded up, so that the reconstructed expectation values
        have the uncut circuit's variance bound.
        """
        shots = shots or DEFAULT_SHOTS
        active = _ACTIVE_SESSION.get()
        if active is None or active.cut_shots == "job":
            return shots
        # Rounded first: 1.5 computed as 1.5000000000000002 must not cost one shot more
        return max(shots, math.ceil(round(shots * variance_factor, 6)))

    @classmethod
    def _record_generation_time(cls, elapsed: float) -> None:
        """Add subexperiment generation time to the active session (untimed outside one)."""
        active = _ACTIVE_SESSION.get()
        if active is not None:
            active.generation_seconds += elapsed

    @staticmethod
    def get_max_capacity(machines: dict[str, MachineCharacteristic] | None) -> int:
        """Extract the maximum qubit capacity across available machines."""
        if not machines:
            return 0
        return max((m.capacity for m in machines.values()), default=0)

    @staticmethod
    def can_cut(job: SchedulerJobInfo | JobInfo, min_qubits: int = 2) -> bool:
        """Check if a circuit is eligible for cutting.

        Eligible circuits must be uncut root circuits (parent_job is None) and have
        qubits >= min_qubits. Shot shards and jobs already split into shards are not
        eligible: cut first, then distribute shots.
        """
        job_info = job.job_info if isinstance(job, SchedulerJobInfo) else job
        if job_info.shot_parent is not None or job_info.shot_shards:
            return False
        return job_info.parent_job is None and job_info.width >= min_qubits

    @classmethod
    def _resolve_sizes(cls, num_qubits: int, cluster_sizes: list[int] | int | None) -> list[int]:
        if cluster_sizes is None:
            half = math.ceil(num_qubits / 2)
            return [half, num_qubits - half]
        if isinstance(cluster_sizes, int):
            return cls.calculate_cluster_sizes(num_qubits, target_qubits=cluster_sizes)
        return list(cluster_sizes)

    @classmethod
    def estimate_cut(
        cls,
        job: SchedulerJobInfo | JobInfo,
        cluster_sizes: list[int] | int | None = None,
    ) -> CutPlan | None:
        """Cheapest cut for these sizes and its cost, without generating subexperiments.

        Returns None if the job can't be cut into these sizes.
        """
        job_info = job.job_info if isinstance(job, SchedulerJobInfo) else job
        if not job_info.circuit or not cls.can_cut(job):
            return None
        num_qubits = job_info.width
        resolved_sizes = cls._resolve_sizes(num_qubits, cluster_sizes)
        if sum(resolved_sizes) != num_qubits:
            return None
        return cls._cutter.plan_by_partition_sizes(parent_job=job_info, partition_sizes=resolved_sizes)

    @classmethod
    def within_budget(
        cls,
        plan: CutPlan | None,
        *,
        max_subexperiments: int | _Unset | None = _UNSET,
    ) -> bool:
        """Whether a cut plan respects the subexperiment budget."""
        budget = cls._current_max_subexperiments(max_subexperiments)
        return plan is not None and (budget is None or plan.num_subexperiments <= budget)

    @classmethod
    def estimate_overhead(
        cls,
        job: SchedulerJobInfo | JobInfo,
        cluster_sizes: list[int] | int | None = None,
    ) -> float:
        """Estimate QPD sampling overhead factor before committing to cut.

        Args:
            job: SchedulerJobInfo or JobInfo.
            cluster_sizes: Desired partition sizes (list of ints or integer target).

        Returns:
            Sampling overhead of the cheapest cut (e.g. 9.0 for 1 cut CNOT, 81.0 for 2).
            Returns 0.0 if not cuttable.
        """
        plan = cls.estimate_cut(job, cluster_sizes)
        return plan.overhead if plan is not None else 0.0

    @staticmethod
    def calculate_cluster_sizes(
        num_qubits: int,
        target_qubits: int,
        mode: str = "half",
    ) -> list[int]:
        """Calculate desired cluster sizes for cutting a circuit.

        Args:
            num_qubits: Total number of qubits in the circuit.
            target_qubits: Upper bound or target capacity for each subcircuit.
            mode: 'half' (equal-sized pieces, e.g. 12 qubits at target 5 gives [4, 4, 4]) or
                  'greedy' (packs target_qubits first, e.g. [5, 5, 2]).

        Returns:
            List of integers representing the qubit sizes of each subcircuit.
        """
        if mode not in {"half", "greedy"}:
            raise ValueError(f"Unknown cutting mode '{mode}'. Available modes: 'half', 'greedy'.")

        if num_qubits <= target_qubits:
            # When cutting a circuit that already fits within target_qubits:
            # Default to splitting into two balanced halves
            half = math.ceil(num_qubits / 2)
            return [half, num_qubits - half]

        if mode == "greedy":
            sizes = []
            remaining = num_qubits
            while remaining > target_qubits:
                sizes.append(target_qubits)
                remaining -= target_qubits
            if remaining > 0:
                sizes.append(remaining)
            return sizes

        # Half (default): equal-sized pieces
        num_parts = math.ceil(num_qubits / target_qubits)
        base = num_qubits // num_parts
        remainder = num_qubits % num_parts
        return [base + (1 if i < remainder else 0) for i in range(num_parts)]

    @classmethod
    def cut_job(
        cls,
        job: SchedulerJobInfo | JobInfo,
        cluster_sizes: list[int] | int | None = None,
        *,
        max_subexperiments: int | _Unset | None = _UNSET,
    ) -> dict[str, SchedulerJobInfo]:
        """Cut a single circuit job and automatically update all constraints and metadata.

        Args:
            job: SchedulerJobInfo or JobInfo to be cut.
            cluster_sizes: Either explicit list of partition sizes (e.g. [5, 2] or [4, 3]),
                           or an integer target_qubits (e.g. 5), or None (defaults to splitting in half).
            max_subexperiments: Optional override for the subexperiment budget.

        Returns:
            Dictionary of {child_name: SchedulerJobInfo} with updated constraints and links.

        Raises:
            CutBudgetExceeded: If the cheapest cut exceeds `max_subexperiments`.
        """
        s_job = job if isinstance(job, SchedulerJobInfo) else SchedulerJobInfo(job_info=job)
        job_info = s_job.job_info
        if not job_info.circuit:
            raise ValueError(f"Job {job_info.job_name} has no valid circuit to cut.")

        num_qubits = job_info.width
        cutter = cls._cutter
        resolved_sizes = cls._resolve_sizes(num_qubits, cluster_sizes)
        budget = cls._current_max_subexperiments(max_subexperiments)

        logger.info(
            "[Circuit Cutting Tool] Cutting %s (%s qubits) into clusters %s...",
            job_info.job_name, num_qubits, resolved_sizes,
        )

        started = time.perf_counter()
        try:
            children_jobs = cutter.cut_by_partition_sizes(
                parent_job=job_info,
                partition_sizes=resolved_sizes,
                max_subexperiments=budget,
            )
        finally:
            cls._record_generation_time(time.perf_counter() - started)

        return cls._wrap_children(s_job, children_jobs)

    @classmethod
    def _wrap_children(cls, s_job: SchedulerJobInfo, children_jobs: dict[str, JobInfo]) -> dict[str, SchedulerJobInfo]:
        context = s_job.job_info.cutting_context
        for child in children_jobs.values():
            if child.subexperiments and context is not None:
                child.shots = cls.subexperiment_shots(child.shots, context.variance_factor)
        sub_sizes = [c.num_qubits for c in children_jobs.values()]
        logger.info(
            "  -> Generated %d subcircuits: %s qubits (overhead: %g)",
            len(children_jobs), sub_sizes, s_job.job_info.cutting_overhead,
        )
        return {
            child_name: SchedulerJobInfo(
                job_info=child_job,
                assigned_machine=None,
                dispatch_order=None,
                depends_on=list(s_job.depends_on) if s_job.depends_on else None,
            )
            for child_name, child_job in children_jobs.items()
        }

    @classmethod
    def estimate_fit(
        cls,
        job: SchedulerJobInfo | JobInfo,
        max_width: int,
        cluster_sizes: list[int] | int | None = None,
        *,
        cut_type: str | _Unset = _UNSET,
    ) -> FitPlan | None:
        """Cheapest cut of the configured cut_type into subcircuits of <= max_width qubits.

        cluster_sizes are the sizes a gate cut uses (default: calculate_cluster_sizes of
        max_width). Nothing is generated. None if the job can't be cut so.
        """
        job_info = job.job_info if isinstance(job, SchedulerJobInfo) else job
        if not job_info.circuit or not cls.can_cut(job):
            return None
        num_qubits = job_info.width
        sizes = cls._resolve_sizes(num_qubits, cluster_sizes if cluster_sizes is not None else max_width)
        return cls._cutter.plan_to_fit(job_info, max_width, sizes, cls._current_cut_type(cut_type))

    @classmethod
    def cut_to_fit(
        cls,
        job: SchedulerJobInfo | JobInfo,
        max_width: int,
        cluster_sizes: list[int] | int | None = None,
        *,
        cut_type: str | _Unset = _UNSET,
        max_subexperiments: int | _Unset | None = _UNSET,
    ) -> dict[str, SchedulerJobInfo]:
        """Cut a job so every subcircuit fits max_width qubits, with the configured cut_type.

        With cut_type "gate" this is cut_job(job, cluster_sizes). With "wire" or "auto" the
        subcircuits' number and sizes come from the cut (a wire cut adds a qubit), each at
        most max_width.

        Raises:
            CutBudgetExceeded: If no such cut exists within `max_subexperiments`.
        """
        active_cut_type = cls._current_cut_type(cut_type)
        budget = cls._current_max_subexperiments(max_subexperiments)
        if active_cut_type not in CUT_TYPES:
            raise ValueError(f"cut_type must be one of {CUT_TYPES}, got {active_cut_type!r}.")
        if active_cut_type == "gate":
            return cls.cut_job(
                job,
                cluster_sizes=cluster_sizes if cluster_sizes is not None else max_width,
                max_subexperiments=budget,
            )
        s_job = job if isinstance(job, SchedulerJobInfo) else SchedulerJobInfo(job_info=job)
        job_info = s_job.job_info
        if not job_info.circuit:
            raise ValueError(f"Job {job_info.job_name} has no valid circuit to cut.")
        num_qubits = job_info.width
        sizes = cls._resolve_sizes(num_qubits, cluster_sizes if cluster_sizes is not None else max_width)
        logger.info(
            "[Circuit Cutting Tool] Cutting %s (%s qubits) into subcircuits of <= %s qubits (%s cuts)...",
            job_info.job_name, num_qubits, max_width, active_cut_type,
        )
        started = time.perf_counter()
        try:
            children_jobs = cls._cutter.cut_to_fit(
                parent_job=job_info,
                max_width=max_width,
                gate_sizes=sizes,
                cut_type=active_cut_type,
                max_subexperiments=budget,
            )
        finally:
            cls._record_generation_time(time.perf_counter() - started)
        return cls._wrap_children(s_job, children_jobs)

    @classmethod
    def cut_marked_wires(
        cls,
        job: SchedulerJobInfo | JobInfo,
        marked_circuit: QuantumCircuit,
        partition_labels: list | None = None,
        *,
        max_subexperiments: int | _Unset | None = _UNSET,
    ) -> dict[str, SchedulerJobInfo]:
        """Cut a job at the CutWire markers of `marked_circuit` (see CircuitCutter.cut_marked_wires).

        For algorithms with their own wire-cut placement (FitCut). Respects max_subexperiments.
        """
        s_job = job if isinstance(job, SchedulerJobInfo) else SchedulerJobInfo(job_info=job)
        job_info = s_job.job_info
        budget = cls._current_max_subexperiments(max_subexperiments)
        logger.info("[Circuit Cutting Tool] Cutting %s at the algorithm's wire cuts...", job_info.job_name)
        started = time.perf_counter()
        try:
            children_jobs = cls._cutter.cut_marked_wires(
                job_info, marked_circuit, partition_labels, max_subexperiments=budget,
            )
        finally:
            cls._record_generation_time(time.perf_counter() - started)
        return cls._wrap_children(s_job, children_jobs)

    @classmethod
    def cut_jobs(
        cls,
        jobs: dict[str, SchedulerJobInfo],
        target_qubits: int | None = None,
        min_qubits: int = 2,
        *,
        cut_type: str | _Unset = _UNSET,
        max_subexperiments: int | _Unset | None = _UNSET,
    ) -> dict[str, SchedulerJobInfo]:
        """Cut all eligible uncut circuits in the jobs pool and update constraints.

        Args:
            jobs: Dictionary of SchedulerJobInfo.
            target_qubits: Desired target capacity for subcircuits (optional).
            min_qubits: Minimum qubit count to qualify for cutting (default: 2).
            cut_type: Optional override for cutting mode ('gate', 'wire', 'auto').
            max_subexperiments: Optional override for the subexperiment budget.

        Jobs whose cheapest cut exceeds the subexperiment budget are kept uncut.

        Returns:
            Updated dictionary of SchedulerJobInfo with cut subcircuits replacing original jobs.
        """
        active_cut_type = cls._current_cut_type(cut_type)
        budget = cls._current_max_subexperiments(max_subexperiments)
        updated_jobs: dict[str, SchedulerJobInfo] = {}
        for job_name, s_job in jobs.items():
            if cls.can_cut(s_job, min_qubits=min_qubits):
                try:
                    if active_cut_type == "gate":
                        updated_jobs.update(
                            cls.cut_job(s_job, cluster_sizes=target_qubits, max_subexperiments=budget)
                        )
                    else:
                        num_qubits = s_job.job_info.width
                        sizes = cls._resolve_sizes(num_qubits, target_qubits)
                        updated_jobs.update(
                            cls.cut_to_fit(
                                s_job,
                                max(sizes),
                                cluster_sizes=sizes,
                                cut_type=active_cut_type,
                                max_subexperiments=budget,
                            )
                        )
                except CutBudgetExceeded as reason:
                    logger.warning("  -> Left uncut: %s", reason)
                    updated_jobs[job_name] = s_job  # optional cut over budget: run whole
            else:
                updated_jobs[job_name] = s_job
        return updated_jobs

