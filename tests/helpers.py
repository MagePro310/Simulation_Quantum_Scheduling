"""Builders and checks shared by the tests (import with `from helpers import ...`).

Jobs:      `benchmark_job` / `circuit_job` build a JobInfo, `scheduled` wraps one in a
           SchedulerJobInfo, `scheduler_job` does both for a benchmark circuit.
Machines:  `cluster(name=BackendClass, ...)` builds calibrated fake-backend machines;
           `belem_jakarta()` and `belem_bogota()` are the two clusters most tests use;
           `abstract_machines(5, 7)` builds machines m0, m1, ... with no backend at all.
Checks:    `machine_queue` and `assert_one_at_a_time` read a schedule back per machine.
"""

from __future__ import annotations

from itertools import pairwise

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import QuantumCircuit
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeBogotaV2, FakeJakartaV2

from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit

# ------------------------------------------------------------------ jobs


def circuit_job(name: str, circuit: QuantumCircuit, *, shots: int = 1024, arrival_time: float | None = 0.0,
                priority: int | None = None, num_qubits: int | None = None) -> JobInfo:
    """A job running `circuit` (num_qubits defaults to the circuit's width)."""
    return JobInfo(job_name=name, circuit=circuit, num_qubits=circuit.num_qubits if num_qubits is None else num_qubits,
                   shots=shots, arrival_time=arrival_time, priority=priority)


def benchmark_job(name: str, qubits: int, benchmark: str = "ghz", **kwargs) -> JobInfo:
    """A job running a benchmark circuit as the engine loads it (`load_benchmark_circuit`)."""
    return circuit_job(name, load_benchmark_circuit(benchmark, qubits), **kwargs)


def ghz_alg_job(name: str, qubits: int, shots: int = 1024) -> JobInfo:
    """A GHZ job built from MQT Bench's ALG level (plain h + cx; measured)."""
    circuit = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=qubits)
    return JobInfo(job_name=name, circuit=circuit, num_qubits=qubits, shots=shots, arrival_time=0)


def scheduled(job: JobInfo, **kwargs) -> SchedulerJobInfo:
    """Wrap a job for an algorithm (assigned_machine, dispatch_order, depends_on as given)."""
    return SchedulerJobInfo(job_info=job, **kwargs)


def scheduler_job(name: str, qubits: int, benchmark: str = "ghz", **kwargs) -> SchedulerJobInfo:
    """`scheduled(benchmark_job(...))`: the usual input of an algorithm's execute()."""
    return scheduled(benchmark_job(name, qubits, benchmark, **kwargs))


# ------------------------------------------------------------------ machines


def cluster(**backends) -> dict[str, MachineCharacteristic]:
    """Machines named as the keywords, on new instances of the given fake backend classes."""
    machines = {}
    for name, backend_class in backends.items():
        backend = backend_class()
        machines[name] = MachineCharacteristic(name=name, quantum_machine=backend, capacity=backend.num_qubits)
    return machines


def belem_jakarta() -> dict[str, MachineCharacteristic]:
    """belem (5 qubits) and jakarta (7 qubits)."""
    return cluster(belem=FakeBelemV2, jakarta=FakeJakartaV2)


def belem_bogota() -> dict[str, MachineCharacteristic]:
    """belem and bogota, both 5 qubits."""
    return cluster(belem=FakeBelemV2, bogota=FakeBogotaV2)


def abstract_machines(*capacities: int, rep_delay: float | None = 0.0) -> dict[str, MachineCharacteristic]:
    """Machines m0, m1, ... of these capacities with no backend (estimators fall back to depth)."""
    return {
        f"m{i}": MachineCharacteristic(name=f"m{i}", quantum_machine=None, capacity=capacity, rep_delay=rep_delay)
        for i, capacity in enumerate(capacities)
    }


# ------------------------------------------------------------------ checks


def machine_queue(result: dict[str, SchedulerJobInfo], machine: str) -> list[SchedulerJobInfo]:
    """The jobs assigned to `machine`, in dispatch order."""
    return sorted((j for j in result.values() if j.assigned_machine == machine), key=lambda j: j.dispatch_order)


def assert_one_at_a_time(result: dict[str, SchedulerJobInfo], *, consecutive_orders: bool = False) -> None:
    """Every job waits for the job before it on its machine (no two run together).

    With `consecutive_orders`, each machine's dispatch orders are also 0, 1, 2, ...
    """
    for machine in {j.assigned_machine for j in result.values()}:
        queue = machine_queue(result, machine)
        if consecutive_orders:
            assert [j.dispatch_order for j in queue] == list(range(len(queue)))
        for previous, current in pairwise(queue):
            assert any(dep is previous.job_info for dep in current.depends_on)
