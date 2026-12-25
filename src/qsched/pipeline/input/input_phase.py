"""Phase 1 of the pipeline: build the circuits and machines described by the config.

    config.workload  ->  {job name: JobInfo}               (one benchmark circuit per job)
    config.machines  ->  {backend name: MachineCharacteristic}

Nothing is scheduled or run here.
"""

from __future__ import annotations

import random
from typing import Any

from qsched.backends import get_fake_backend
from qsched.core.job import DEFAULT_SHOTS, JobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.schedule_result import ResultOfSchedule
from qsched.core.simulation_config import JobSpec, SimulationConfig
from qsched.log import get_logger
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit
from qsched.utils.seeding import derive_seed

logger = get_logger(__name__)

DEFAULT_ARRIVAL_TIME = 0.0
DEFAULT_PRIORITY = 1


def parse_job_spec(job_spec: JobSpec) -> tuple[int, int, float, int]:
    """Read (qubits, shots, arrival_time, priority) from one entry of `workload.jobs`.

    Three forms are accepted:
        {qubits: 4, shots: 1024, arrival_time: 0, priority: 1}   (missing keys use defaults)
        [4, 1024, 0, 1]                                          (trailing items optional)
        4                                                        (qubits only)
    """
    if isinstance(job_spec, dict):
        return (
            int(job_spec.get("qubits", 2)),
            int(job_spec.get("shots", DEFAULT_SHOTS)),
            float(job_spec.get("arrival_time", DEFAULT_ARRIVAL_TIME)),
            int(job_spec.get("priority", DEFAULT_PRIORITY)),
        )
    if isinstance(job_spec, (tuple, list)):
        return (
            int(job_spec[0]),
            int(job_spec[1]) if len(job_spec) > 1 else DEFAULT_SHOTS,
            float(job_spec[2]) if len(job_spec) > 2 else DEFAULT_ARRIVAL_TIME,
            int(job_spec[3]) if len(job_spec) > 3 else DEFAULT_PRIORITY,
        )
    return int(job_spec), DEFAULT_SHOTS, DEFAULT_ARRIVAL_TIME, DEFAULT_PRIORITY


class InputPhase:
    """Build the jobs and machines of one run from its SimulationConfig."""

    def __init__(self, config: SimulationConfig | dict[str, Any] | None = None) -> None:
        self.config = SimulationConfig.resolve(config)

    def create_input(
        self, capture_result_schedule: ResultOfSchedule
    ) -> tuple[dict[str, JobInfo], dict[str, MachineCharacteristic]]:
        """Return (jobs by name, machines by backend name) and record them in the capture."""
        jobs = self._create_circuit_jobs()
        machines = self._setup_quantum_machines()

        capture_result_schedule.num_jobs = len(jobs)
        capture_result_schedule.benchmark = self.config.workload.benchmark
        capture_result_schedule.average_qubits = _average_qubits(jobs)
        capture_result_schedule.name_machines = list(machines)

        logger.info("Created circuit jobs: %s", "".join(
            f"[{job_name}: {job.require_circuit().num_qubits} qubits] " for job_name, job in jobs.items()
        ))
        logger.info("Created quantum machines: %s", "".join(
            f"[{machine_name}: {machine.capacity} qubits] " for machine_name, machine in machines.items()
        ))

        return jobs, machines

    def _create_circuit_jobs(self) -> dict[str, JobInfo]:
        """One job per `workload.jobs` entry, or random sizes from `workload.generator`.

        An explicit `jobs` list wins; the generator is used only when `jobs` is empty.
        """
        workload = self.config.workload
        if workload.jobs:
            return {
                job_name: self._make_job(job_name, *parse_job_spec(job_spec))
                for job_name, job_spec in workload.jobs.items()
            }

        if workload.generator:
            generator = workload.generator
            rng = random.Random(self.config.execution.seed)
            num_jobs = int(generator.get("num_jobs", 4))
            min_qubits = int(generator.get("min_qubits", 2))
            max_qubits = int(generator.get("max_qubits", 7))
            shots = _draw_shots(generator.get("shots", DEFAULT_SHOTS), num_jobs, self.config.execution.seed)
            return {
                f"job{i}": self._make_job(
                    f"job{i}", rng.randint(min_qubits, max_qubits), shots[i - 1],
                    DEFAULT_ARRIVAL_TIME, DEFAULT_PRIORITY,
                )
                for i in range(1, num_jobs + 1)
            }

        raise ValueError(
            "No circuits specified in workload configuration. Must provide 'jobs' or 'generator'."
        )

    def _make_job(
        self, job_name: str, num_qubits: int, shots: int, arrival_time: float, priority: int
    ) -> JobInfo:
        """Load the benchmark circuit of this width and wrap it in a JobInfo."""
        circuit = load_benchmark_circuit(self.config.workload.benchmark, num_qubits)
        return JobInfo(
            job_name=job_name,
            circuit=circuit,
            num_qubits=circuit.num_qubits,
            shots=shots,
            arrival_time=arrival_time,
            priority=priority,
        )

    def _setup_quantum_machines(self) -> dict[str, MachineCharacteristic]:
        """One MachineCharacteristic per backend in `config.machines`, keyed by backend name."""
        if not self.config.machines:
            raise ValueError("No quantum machines specified in configuration.")

        machines: dict[str, MachineCharacteristic] = {}
        for class_name in self.config.machines:
            backend = get_fake_backend(class_name)
            machines[backend.name] = MachineCharacteristic(
                name=backend.name,
                quantum_machine=backend,
                capacity=backend.num_qubits,
                rep_delay=self.config.execution.rep_delay,  # None: the backend's default
                crosstalk_factor=self.config.execution.crosstalk_factor,
                optimization_level=self.config.execution.optimization_level,
                batch_overhead=self.config.execution.batch_overhead,
            )
        return machines


def _draw_shots(spec: int | list[int], num_jobs: int, seed: int) -> list[int]:
    """Shots of each generated job: the same number for all, or one drawn from a list per job.

    The draws have a stream of their own, so the jobs' widths are the same either way.
    """
    if not isinstance(spec, (list, tuple)):
        return [int(spec)] * num_jobs
    if not spec or min(spec) < 1:
        raise ValueError(f"workload.generator.shots must list positive shot counts, got {spec}.")
    rng = random.Random(derive_seed(seed, "job shots"))
    return [int(rng.choice(spec)) for _ in range(num_jobs)]


def _average_qubits(jobs: dict[str, JobInfo]) -> float:
    """Mean circuit width of the workload (0.0 when it is empty)."""
    if not jobs:
        return 0.0
    return sum(job.require_circuit().num_qubits for job in jobs.values()) / len(jobs)
