"""Calibration-based estimates shared by the paper algorithms (QGroup, MILQ, ...).

Papers that schedule on device data (gate durations, error rates) need the job compiled
for each candidate machine. These helpers compile exactly as the execution phase does
(`CircuitPreparation.prepare_batch`), so an estimate and the run it predicts use the same
transpiled circuit. They are separate from `utils/timing.py::estimate_job_duration`,
the pre-compilation proxy that FFD and LPT use by design.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from qiskit import QuantumCircuit
from qiskit.circuit import CircuitInstruction
from qiskit.transpiler import Target

from qsched.core.execution import PreparedBatch
from qsched.core.job import DEFAULT_SHOTS, JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.utils.circuits import NON_GATES
from qsched.utils.timing import num_circuit_runs, shots_duration

# Transpiler seed for estimates; the engine uses execution.seed for the real run
ESTIMATE_SEED = 0
# Per-shot time (seconds per layer) for a machine without calibration data (unit tests)
UNCALIBRATED_LAYER_TIME = 1e-7


def representative_circuit(job_info: JobInfo) -> QuantumCircuit:
    """The circuit run per shot: a cut subcircuit's first subexperiment, else the job's."""
    if job_info.subexperiments:
        return job_info.subexperiments[0]
    return job_info.require_circuit()


def representative_job(job_info: JobInfo) -> JobInfo:
    """The job's representative circuit as a job of its own, ready to compile."""
    circuit = representative_circuit(job_info)
    return JobInfo(job_name=job_info.job_name, circuit=circuit, num_qubits=circuit.num_qubits)


def is_calibrated(machine: MachineCharacteristic) -> bool:
    """True if the machine has a backend target to compile against."""
    backend = machine.quantum_machine
    return backend is not None and getattr(backend, "target", None) is not None


def compile_jobs(machine: MachineCharacteristic, jobs: dict[str, JobInfo]) -> PreparedBatch:
    """Compile jobs together exactly as the execution phase composes a batch."""
    from qsched.pipeline.execution.circuit_composer import CircuitPreparation

    return CircuitPreparation().prepare_batch(machine, jobs, seed=ESTIMATE_SEED)


def fits(job_info: JobInfo, machine: MachineCharacteristic) -> bool:
    """True if the job's circuit fits the machine's capacity (and its backend's width)."""
    return representative_circuit(job_info).num_qubits <= machine.usable_qubits


def fitting_machines(
    name: str, job: SchedulerJobInfo, machines: dict[str, MachineCharacteristic], algorithm: str
) -> list[str]:
    """Machines the job fits on, in machine order; raise (naming the algorithm) if there is none."""
    candidates = [m for m, machine in machines.items() if fits(job.job_info, machine)]
    if not candidates:
        raise ValueError(f"{algorithm}: job '{name}' fits no machine.")
    return candidates


def _prepare_alone(job_info: JobInfo, machine: MachineCharacteristic) -> PreparedBatch:
    """The job's representative circuit compiled as a batch of its own."""
    return compile_jobs(machine, {job_info.job_name or "job": representative_job(job_info)})


def processing_time(job_info: JobInfo, machine: MachineCharacteristic, circuit_runs: int | None = None) -> float:
    """Seconds the engine needs to run the job alone on the machine.

    The engine's own model: the machine's batch_overhead, then shots x (transpiled duration per
    shot + rep_delay), once per circuit the job runs (every QPD subexperiment of a cut
    subcircuit; `circuit_runs` gives their number for a cut that is only planned). A machine
    without calibration falls back to a depth proxy per shot.
    """
    if is_calibrated(machine):
        per_shot = _prepare_alone(job_info, machine).duration_per_shot
    else:
        per_shot = max(representative_circuit(job_info).depth(), 1) * UNCALIBRATED_LAYER_TIME
    shots = job_info.shots or DEFAULT_SHOTS
    # rep_delay is always set once the machine exists (MachineCharacteristic.__post_init__)
    runs = num_circuit_runs(job_info) if circuit_runs is None else circuit_runs
    return machine.batch_overhead + shots_duration(per_shot, shots, machine.rep_delay or 0.0) * runs


_NON_OPERATIONS = ("barrier", "delay")


def _calibration(
    target: Target, instruction: CircuitInstruction, compiled: QuantumCircuit
) -> tuple[float | None, float | None]:
    """(duration, error) of one instruction from the backend target; (None, None) if absent."""
    qargs = tuple(compiled.find_bit(q).index for q in instruction.qubits)
    try:
        properties = target[instruction.operation.name][qargs]
    except (KeyError, TypeError):
        return None, None
    if properties is None:
        return None, None
    return properties.duration, properties.error


def critical_path_gate_time(compiled: QuantumCircuit, target: Target, include_measure: bool = False) -> float:
    """Seconds along the critical path of a compiled circuit, summing calibrated gate lengths.

    Each operation starts when all its qubits are free; the result is the latest finish.
    Barriers and delays are skipped, and measurements too unless include_measure.
    """
    ready = [0.0] * compiled.num_qubits
    for instruction in compiled.data:
        name = instruction.operation.name
        if name in _NON_OPERATIONS or (name == "measure" and not include_measure):
            continue
        qubits = [compiled.find_bit(q).index for q in instruction.qubits]
        if not qubits:
            continue
        duration, _ = _calibration(target, instruction, compiled)
        finish = max(ready[q] for q in qubits) + (duration or 0.0)
        for q in qubits:
            ready[q] = finish
    return max(ready, default=0.0)


def success_probability(compiled: QuantumCircuit, target: Target, include_readout: bool = True) -> float:
    """Product of (1 - calibrated error) over every operation of a compiled circuit,
    readout included unless `include_readout` is False (the ESP / EPST estimate)."""
    probability = 1.0
    for instruction in compiled.data:
        if instruction.operation.name in _NON_OPERATIONS:
            continue
        if not include_readout and instruction.operation.name == "measure":
            continue
        _, error = _calibration(target, instruction, compiled)
        probability *= 1.0 - (error or 0.0)
    return probability


def compile_alone(job_info: JobInfo, machine: MachineCharacteristic) -> QuantumCircuit:
    """The job's representative circuit compiled alone for the machine, as the engine would."""
    return _prepare_alone(job_info, machine).transpiled_circuit


def estimated_fidelity(job_info: JobInfo, machine: MachineCharacteristic) -> float:
    """Success probability of the job compiled alone for the machine (1.0 without calibration)."""
    if not is_calibrated(machine):
        return 1.0
    return success_probability(compile_alone(job_info, machine), machine.quantum_machine.target)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def mean_gate_errors(target: Target) -> tuple[float, float]:
    """Device-average (one-qubit, two-qubit) gate error over every calibrated instance."""
    one: list[float] = []
    two: list[float] = []
    other: list[float] = []  # gates on three or more qubits: not averaged
    for name in target.operation_names:
        if name in NON_GATES:
            continue
        for qargs, properties in (target[name] or {}).items():
            if qargs is None or properties is None or properties.error is None:
                continue
            (one if len(qargs) == 1 else two if len(qargs) == 2 else other).append(properties.error)
    return _mean(one), _mean(two)


def mean_durations(target: Target) -> tuple[float, float, float]:
    """Device-average (one-qubit gate, two-qubit gate, measurement) duration in seconds."""
    one: list[float] = []
    two: list[float] = []
    measure: list[float] = []
    for name in target.operation_names:
        if name in NON_GATES and name != "measure":
            continue
        for qargs, properties in (target[name] or {}).items():
            if qargs is None or properties is None or not properties.duration:
                continue
            bucket = measure if name == "measure" else one if len(qargs) == 1 else two if len(qargs) == 2 else None
            if bucket is not None:
                bucket.append(properties.duration)
    return _mean(one), _mean(two), _mean(measure)


def gate_counts(compiled: QuantumCircuit) -> tuple[int, int]:
    """(one-qubit, two-qubit) gate counts of a compiled circuit, measurements excluded."""
    one = two = 0
    for instruction in compiled.data:
        if instruction.operation.name in NON_GATES:
            continue
        arity = len(instruction.qubits)
        one += arity == 1
        two += arity == 2
    return one, two


def per_job_success_probability(machine: MachineCharacteristic, jobs: dict[str, JobInfo]) -> dict[str, float]:
    """Success probability of each job when the jobs are compiled together on the machine.

    The jobs are composed as the engine composes a batch (in dict order). An operation
    counts against every job owning one of its physical qubits, where a job owns the
    physical qubits its virtual qubits start and end on (routing SWAPs between two jobs
    count against both). Returns 1.0 for every job on an uncalibrated machine.
    """
    if not is_calibrated(machine):
        return dict.fromkeys(jobs, 1.0)
    target = machine.quantum_machine.target
    compiled = compile_jobs(machine, jobs).transpiled_circuit
    initial = compiled.layout.initial_index_layout(filter_ancillas=True)
    final = compiled.layout.final_index_layout(filter_ancillas=True)
    owner: dict[int, set[str]] = {}
    offset = 0
    for name, info in jobs.items():
        width = info.require_circuit().num_qubits
        for virtual in range(offset, offset + width):
            for physical in (initial[virtual], final[virtual]):
                owner.setdefault(physical, set()).add(name)
        offset += width

    log_success = dict.fromkeys(jobs, 0.0)
    for instruction in compiled.data:
        if instruction.operation.name in _NON_OPERATIONS:
            continue
        _, error = _calibration(target, instruction, compiled)
        if error is None:
            continue
        qargs = [compiled.find_bit(q).index for q in instruction.qubits]
        for name in set().union(*(owner.get(q, set()) for q in qargs)):
            log_success[name] += math.log(max(1.0 - error, 1e-12))
    return {name: math.exp(value) for name, value in log_success.items()}
