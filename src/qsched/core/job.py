"""Domain models for quantum circuit jobs and execution results.

Three objects follow one circuit through the pipeline:

    JobInfo            what to run: the circuit, its shots and, once cut or split, its links
    SchedulerJobInfo   where and when to run it: wraps a JobInfo with the algorithm's decisions
    ExecutionResult    what happened: the engine's outcome for one scheduled job

Every field defaults to None so that algorithms can build partial objects for their own
estimates, but the jobs the pipeline creates always fill the fields marked "always set".
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from qiskit import QuantumCircuit
from qiskit.primitives.containers import PrimitiveResult

if TYPE_CHECKING:  # the cutting module imports this one
    from qsched.pipeline.schedule.cutting.cutter_pipeline import CuttingContext

# Shots of a job that doesn't specify them
DEFAULT_SHOTS = 1024

# Bitstring -> count. Fractional for an exact ideal distribution (expected counts).
Counts = dict[str, float]


class JobStatus(StrEnum):
    """Status of a job's result, and of a batch (RUNNING, then SUCCEEDED or FAILED).

    A StrEnum: each member is equal to, hashes like and prints as its plain string.
    """

    PENDING = "PENDING"  # waiting for its machine, arrival time or dependencies
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"  # never ran: a dependency failed or was blocked


@dataclass
class JobInfo:
    """One circuit to run: a submitted job, a cut subcircuit or a shot shard.

    Always set (by InputPhase, and copied to every subcircuit and shard):
        job_name, circuit, num_qubits, shots, arrival_time, priority

    Set only after circuit cutting:
        on the parent:      children_jobs, cutting_context, cutting_overhead
        on each subcircuit: parent_job, partition_label, subexperiments, cutting_overhead

    Set only after shot splitting:
        on the split job:   shot_shards
        on each shard:      shot_parent (the shard runs part of its shots)

    A job is a root (one the user submitted) when both parent_job and shot_parent are None.
    """

    # What to run
    job_name: str | None = None
    circuit: QuantumCircuit | None = None
    num_qubits: int | None = None
    shots: int | None = None

    # Inputs for scheduling decisions
    arrival_time: float | None = None
    priority: int | None = None

    # Circuit cutting (see pipeline/schedule/cutting/)
    parent_job: JobInfo | None = None
    children_jobs: dict[str, JobInfo] | None = None
    partition_label: str | None = None
    subexperiments: list[QuantumCircuit] | None = None  # QPD variants a subcircuit runs
    cutting_context: CuttingContext | None = None  # needed to reconstruct the parent
    cutting_overhead: float = 0.0  # QPD sampling overhead of the cut

    # Shot distribution (see pipeline/schedule/shots/)
    shot_parent: JobInfo | None = None
    shot_shards: dict[str, JobInfo] | None = None

    def require_circuit(self) -> QuantumCircuit:
        """The circuit; a job that reaches compilation or dispatch must have one."""
        if self.circuit is None:
            raise ValueError(f"Job {self.job_name!r} has no circuit.")
        return self.circuit

    def require_name(self) -> str:
        """The job name; every job the pipeline creates is named."""
        if self.job_name is None:
            raise ValueError("Job has no name.")
        return self.job_name

    @property
    def width(self) -> int:
        """Qubits the job needs: num_qubits, else the circuit's width, else 0."""
        if self.num_qubits:
            return self.num_qubits
        return self.circuit.num_qubits if self.circuit is not None else 0


@dataclass
class SchedulerJobInfo:
    """A job together with the scheduling algorithm's decisions about it.

    job_info is required. An algorithm must set assigned_machine on every job it
    returns (an unassigned job never runs) and should set dispatch_order, which sorts
    each machine's queue. depends_on lists jobs that must finish before this one starts.

    initial_layout is for algorithms that also place the job's qubits: the physical qubit on
    assigned_machine where each of the circuit's qubits starts. None leaves the placement to
    Qiskit. The jobs of one batch either all have one, on different qubits, or none has.
    """

    job_info: JobInfo
    assigned_machine: str | None = None
    dispatch_order: int | None = None
    depends_on: list[JobInfo | None] | None = None
    initial_layout: tuple[int, ...] | None = None


@dataclass
class ExecutionResult:
    """The engine's outcome for one scheduled job (status moves PENDING -> RUNNING -> final).

    Final statuses are SUCCEEDED, FAILED and BLOCKED (a dependency failed). The
    distributions and fidelity carry data only once a job has SUCCEEDED; for a cut parent,
    uncut_distribution and reconstructed_distribution hold the ideal and reconstructed
    counts compared by its fidelity.
    """

    job_info: JobInfo
    assigned_machine: str | None = None
    distribution_no_noise: Counts | None = None
    distribution_with_noise: Counts | None = None
    fidelity: float | None = None
    tvd: float | None = None
    uncut_distribution: Counts | None = None
    reconstructed_distribution: Counts | None = None
    cutting_overhead: float = 0.0
    start_time: float | None = None
    end_time: float | None = None
    execution_time: float | None = None
    status: str = JobStatus.PENDING
    error_reason: str | None = None
    requested_shots: int = 0
    completed_shots: int = 0
    sub_result: PrimitiveResult | None = None  # Accumulated QPD PrimitiveResult of a cut subcircuit
