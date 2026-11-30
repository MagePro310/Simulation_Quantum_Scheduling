"""Helper module providing a tool library for scheduling algorithms and pre-scheduling to cut circuits."""

import math
import time
from typing import Any, Dict, List
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.pipeline.schedule.cutting.cut_placement import CutBudgetExceeded, CutPlan
from qsched.pipeline.schedule.cutting.cutter_pipeline import CUT_TYPES, CircuitCutter, FitPlan

# Default budget: subexperiments per subcircuit, 6^3 (three cut CNOTs)
DEFAULT_MAX_SUBEXPERIMENTS = 216


class SchedulingCutterHelper:
    """Provides tools for cutting circuits and automatically updating parameters and constraints."""

    # Reusable shared CircuitCutter instance to avoid repetitive object instantiations
    _cutter: CircuitCutter = CircuitCutter()

    # Cut budget: a cut needing more subexperiments per subcircuit is refused
    # (CutBudgetExceeded). SchedulePhase sets it from scheduling.max_subexperiments.
    max_subexperiments: int | None = DEFAULT_MAX_SUBEXPERIMENTS

    # Cut type for cuts that only need subcircuits to fit a width (mandatory cuts and
    # cut_jobs): "gate", "wire" (LO wire cuts) or "auto". Cuts into caller-fixed sizes
    # (cut_job, estimate_cut) are always gate cuts: a wire cut adds a qubit, so it can't
    # produce exact sizes. SchedulePhase sets it from scheduling.cut_type.
    cut_type: str = "gate"

    # Wall time spent generating subcircuits and QPD subexperiments since the last reset.
    # SchedulePhase reads it to keep this mechanical cost out of algorithms' latency.
    _generation_seconds: float = 0.0

    @classmethod
    def reset_generation_time(cls) -> None:
        cls._generation_seconds = 0.0

    @classmethod
    def generation_time(cls) -> float:
        """Seconds spent in cut_job's subexperiment generation since the last reset."""
        return cls._generation_seconds

    @staticmethod
    def get_max_capacity(machines: Dict[str, Any] | None) -> int:
        """Extract the maximum qubit capacity across available machines."""
        if not machines:
            return 0
        return max((getattr(m, "capacity", 0) for m in machines.values()), default=0)

    @staticmethod
    def can_cut(job: SchedulerJobInfo | JobInfo, min_qubits: int = 2) -> bool:
        """Check if a circuit is eligible for cutting.

        Eligible circuits must be uncut root circuits (parent_job is None) and have
        qubits >= min_qubits. Shot shards and jobs already split into shards are not
        eligible: cut first, then distribute shots.
        """
        job_info = job.job_information if isinstance(job, SchedulerJobInfo) else job
        if not job_info:
            return False
        if getattr(job_info, "shot_parent", None) is not None or getattr(job_info, "shot_shards", None):
            return False
        qubits = getattr(job_info, "num_qubits", 0) or getattr(getattr(job_info, "circuit", None), "num_qubits", 0)
        return getattr(job_info, "parent_job", None) is None and qubits >= min_qubits

    @classmethod
    def _resolve_sizes(cls, num_qubits: int, cluster_sizes: List[int] | int | None) -> List[int]:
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
        cluster_sizes: List[int] | int | None = None,
    ) -> CutPlan | None:
        """Cheapest cut for these sizes and its cost, without generating subexperiments.

        Returns None if the job can't be cut into these sizes.
        """
        job_info = job.job_information if isinstance(job, SchedulerJobInfo) else job
        if not job_info or not job_info.circuit or not cls.can_cut(job):
            return None
        num_qubits = getattr(job_info, "num_qubits", 0) or getattr(job_info.circuit, "num_qubits", 0)
        resolved_sizes = cls._resolve_sizes(num_qubits, cluster_sizes)
        if sum(resolved_sizes) != num_qubits:
            return None
        return cls._cutter.plan_by_partition_sizes(parent_job=job_info, partition_sizes=resolved_sizes)

    @classmethod
    def within_budget(cls, plan: CutPlan | None) -> bool:
        """Whether a cut plan respects the subexperiment budget."""
        return plan is not None and (
            cls.max_subexperiments is None or plan.num_subexperiments <= cls.max_subexperiments
        )

    @classmethod
    def estimate_overhead(
        cls,
        job: SchedulerJobInfo | JobInfo,
        cluster_sizes: List[int] | int | None = None,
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
    ) -> List[int]:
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
        cluster_sizes: List[int] | int | None = None,
    ) -> Dict[str, SchedulerJobInfo]:
        """Cut a single circuit job and automatically update all constraints and metadata.

        Args:
            job: SchedulerJobInfo or JobInfo to be cut.
            cluster_sizes: Either explicit list of partition sizes (e.g. [5, 2] or [4, 3]),
                           or an integer target_qubits (e.g. 5), or None (defaults to splitting in half).

        Returns:
            Dictionary of {child_name: SchedulerJobInfo} with updated constraints and links.

        Raises:
            CutBudgetExceeded: If the cheapest cut exceeds `max_subexperiments`.
        """
        s_job = job if isinstance(job, SchedulerJobInfo) else SchedulerJobInfo(job_information=job)
        job_info = s_job.job_information
        if not job_info or not job_info.circuit:
            raise ValueError(f"Job {getattr(job_info, 'job_name', 'unknown')} has no valid circuit to cut.")

        num_qubits = job_info.num_qubits or job_info.circuit.num_qubits
        cutter = cls._cutter
        resolved_sizes = cls._resolve_sizes(num_qubits, cluster_sizes)

        print(
            f"[Circuit Cutting Tool] Cutting {job_info.job_name} ({num_qubits} qubits) "
            f"into clusters {resolved_sizes}..."
        )

        started = time.perf_counter()
        try:
            children_jobs = cutter.cut_by_partition_sizes(
                parent_job=job_info,
                partition_sizes=resolved_sizes,
                max_subexperiments=cls.max_subexperiments,
            )
        finally:
            cls._generation_seconds += time.perf_counter() - started

        return cls._wrap_children(s_job, children_jobs)

    @staticmethod
    def _wrap_children(s_job: SchedulerJobInfo, children_jobs: Dict[str, JobInfo]) -> Dict[str, SchedulerJobInfo]:
        sub_sizes = [c.num_qubits for c in children_jobs.values()]
        print(
            f"  -> Generated {len(children_jobs)} subcircuits: "
            f"{sub_sizes} qubits (overhead: {s_job.job_information.cutting_overhead:g})"
        )
        return {
            child_name: SchedulerJobInfo(
                job_information=child_job,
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
        cluster_sizes: List[int] | int | None = None,
    ) -> FitPlan | None:
        """Cheapest cut of the configured cut_type into subcircuits of <= max_width qubits.

        cluster_sizes are the sizes a gate cut uses (default: calculate_cluster_sizes of
        max_width). Nothing is generated. None if the job can't be cut so.
        """
        job_info = job.job_information if isinstance(job, SchedulerJobInfo) else job
        if not job_info or not job_info.circuit or not cls.can_cut(job):
            return None
        num_qubits = getattr(job_info, "num_qubits", 0) or job_info.circuit.num_qubits
        sizes = cls._resolve_sizes(num_qubits, cluster_sizes if cluster_sizes is not None else max_width)
        return cls._cutter.plan_to_fit(job_info, max_width, sizes, cls.cut_type)

    @classmethod
    def cut_to_fit(
        cls,
        job: SchedulerJobInfo | JobInfo,
        max_width: int,
        cluster_sizes: List[int] | int | None = None,
    ) -> Dict[str, SchedulerJobInfo]:
        """Cut a job so every subcircuit fits max_width qubits, with the configured cut_type.

        With cut_type "gate" this is cut_job(job, cluster_sizes). With "wire" or "auto" the
        subcircuits' number and sizes come from the cut (a wire cut adds a qubit), each at
        most max_width.

        Raises:
            CutBudgetExceeded: If no such cut exists within `max_subexperiments`.
        """
        if cls.cut_type not in CUT_TYPES:
            raise ValueError(f"cut_type must be one of {CUT_TYPES}, got {cls.cut_type!r}.")
        if cls.cut_type == "gate":
            return cls.cut_job(job, cluster_sizes=cluster_sizes if cluster_sizes is not None else max_width)
        s_job = job if isinstance(job, SchedulerJobInfo) else SchedulerJobInfo(job_information=job)
        job_info = s_job.job_information
        if not job_info or not job_info.circuit:
            raise ValueError(f"Job {getattr(job_info, 'job_name', 'unknown')} has no valid circuit to cut.")
        num_qubits = job_info.num_qubits or job_info.circuit.num_qubits
        sizes = cls._resolve_sizes(num_qubits, cluster_sizes if cluster_sizes is not None else max_width)
        print(
            f"[Circuit Cutting Tool] Cutting {job_info.job_name} ({num_qubits} qubits) "
            f"into subcircuits of <= {max_width} qubits ({cls.cut_type} cuts)..."
        )
        started = time.perf_counter()
        try:
            children_jobs = cls._cutter.cut_to_fit(
                parent_job=job_info,
                max_width=max_width,
                gate_sizes=sizes,
                cut_type=cls.cut_type,
                max_subexperiments=cls.max_subexperiments,
            )
        finally:
            cls._generation_seconds += time.perf_counter() - started
        return cls._wrap_children(s_job, children_jobs)

    @classmethod
    def cut_marked_wires(
        cls,
        job: SchedulerJobInfo | JobInfo,
        marked_circuit,
        partition_labels: list | None = None,
    ) -> Dict[str, SchedulerJobInfo]:
        """Cut a job at the CutWire markers of `marked_circuit` (see CircuitCutter.cut_marked_wires).

        For algorithms with their own wire-cut placement (FitCut). Respects max_subexperiments.
        """
        s_job = job if isinstance(job, SchedulerJobInfo) else SchedulerJobInfo(job_information=job)
        job_info = s_job.job_information
        print(f"[Circuit Cutting Tool] Cutting {job_info.job_name} at the algorithm's wire cuts...")
        started = time.perf_counter()
        try:
            children_jobs = cls._cutter.cut_marked_wires(
                job_info, marked_circuit, partition_labels, max_subexperiments=cls.max_subexperiments,
            )
        finally:
            cls._generation_seconds += time.perf_counter() - started
        return cls._wrap_children(s_job, children_jobs)

    @classmethod
    def cut_jobs(
        cls,
        jobs: Dict[str, SchedulerJobInfo],
        target_qubits: int | None = None,
        min_qubits: int = 2,
    ) -> Dict[str, SchedulerJobInfo]:
        """Cut all eligible uncut circuits in the jobs pool and update constraints.

        Args:
            jobs: Dictionary of SchedulerJobInfo.
            target_qubits: Desired target capacity for subcircuits (optional).
            min_qubits: Minimum qubit count to qualify for cutting (default: 2).

        Jobs whose cheapest cut exceeds the subexperiment budget are kept uncut.

        Returns:
            Updated dictionary of SchedulerJobInfo with cut subcircuits replacing original jobs.
        """
        updated_jobs: Dict[str, SchedulerJobInfo] = {}
        for job_name, s_job in jobs.items():
            if cls.can_cut(s_job, min_qubits=min_qubits):
                try:
                    if cls.cut_type == "gate":
                        updated_jobs.update(cls.cut_job(s_job, cluster_sizes=target_qubits))
                    else:
                        num_qubits = s_job.job_information.num_qubits or s_job.job_information.circuit.num_qubits
                        sizes = cls._resolve_sizes(num_qubits, target_qubits)
                        updated_jobs.update(cls.cut_to_fit(s_job, max(sizes), cluster_sizes=sizes))
                except CutBudgetExceeded as reason:
                    print(f"  -> Left uncut: {reason}")
                    updated_jobs[job_name] = s_job  # optional cut over budget: run whole
            else:
                updated_jobs[job_name] = s_job
        return updated_jobs

