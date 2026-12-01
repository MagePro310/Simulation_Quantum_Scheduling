"""Models capturing scheduling metadata and simulation execution summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from qsched.core.execution import BatchExecutionRecord


@dataclass
class MachineExecutionResult:
    """Telemetry and utilization metrics for an individual quantum machine."""

    machine_name: str
    utilization: float = 0.0
    busy_time: float = 0.0
    qubit_time: float = 0.0


@dataclass
class ExecutionSummary:
    """Realized execution metrics, machine reports, and batch history.

    Virtual times are in seconds:
    - makespan: total virtual execution makespan
    - average_turnaround_time: mean (completion - arrival) across succeeded jobs
    - average_waiting_time: mean actual waiting time in queue
    - average_fidelity: qubit-weighted mean circuit fidelity across succeeded jobs
    - cluster_qubit_utilization: total qubit space-time over (capacity * makespan)
    - total_cutting_overhead: sum of sampling overhead gamma^2 from circuit cutting
    - crosstalk_exposure: fraction of executed two-qubit gates (shot-weighted) that ran
      alongside a neighbouring two-qubit gate, whatever the crosstalk factor
    """

    makespan: float = 0.0
    average_turnaround_time: float = 0.0
    average_waiting_time: float = 0.0
    average_fidelity: float = 0.0
    cluster_qubit_utilization: float = 0.0
    total_cutting_overhead: float = 0.0
    crosstalk_exposure: float = 0.0
    succeeded_jobs: int = 0
    failed_jobs: int = 0  # Includes rejected jobs
    rejected_jobs: int = 0  # Oversized jobs no cut within budget could make fit
    blocked_jobs: int = 0
    machines: dict[str, MachineExecutionResult] = field(default_factory=dict)
    batches: list[BatchExecutionRecord] = field(default_factory=list)


@dataclass
class ResultOfSchedule:
    """Capture phase metadata and reference to realization execution summary."""

    num_circuits: int = 0
    name_circuits: str = ""
    average_qubits: float = 0.0
    name_machines: list[str] = field(default_factory=list)
    name_schedule: str = ""
    schedule_latency: float = 0.0  # Algorithm decision time, without subexperiment generation
    cutting_time: float = 0.0  # Subexperiment generation time, PreSchedule and algorithm
    setup_time: float = 0.0  # Algorithm's prepare() before timing: loading trained models, not in latency
    exceed_cutting_policy: str = "greedy"
    optional_cutting: bool = False
    optional_cutting_policy: str | None = None
    shot_distribution: bool = False  # Whether any job's shots were split across shards
    rejected_jobs: dict[str, str] = field(default_factory=dict)  # Oversized and uncuttable: name -> reason
    queue_policy: str = "strict"
    seed: int = 0
    workload_fingerprint: str = ""
    git_commit: str = ""
    config: dict[str, Any] = field(default_factory=dict)  # SimulationConfig.to_dict(), plain YAML data
    execution_summary: ExecutionSummary | None = None
