"""Appel: QPU choice by a training-free predicted post-transpilation success probability.

After Appel, "Transpilation-Aware Multi-Vendor QPU Scheduling with Predicted
Post-Transpilation Fidelity" (arXiv:2611.27927) and its code
(github.com/anapaulaappel/QPUScheduler: scheduler/circuit_analysis.py,
experiments/common.py, experiments/e2_fidelity_prediction.py, experiments/x1_contention.py,
scheduler/binding.py). For each job, in arrival order:

  1. Fast stage, no transpilation. On every device the job fits, estimate
       S        = sum over interaction edges (u, v) of w(u, v) max(0, d(phi(u), phi(v)) - 1)
       DN_2q    = k_swap S                    (k_swap = 3; 0 on all-to-all devices)   (1)
       ESP_hat  = (1 - e1)^(r_gate N1) (1 - e2)^(N2 + alpha DN_2q) (1 - e_ro)^n
                  exp(-t_hat / T2)                                                      (2)
     on the circuit in the neutral {u, cx} basis (N1, N2 its one- and two-qubit gates, n
     its qubits, w the two-qubit gate count per qubit pair). phi is a VF2 subgraph
     embedding of the interaction graph into the coupling graph (the first one found),
     else the code's greedy placement; d is the hop distance. r_gate is the code's
     per-native-gate translation factor, e1, e2, e_ro, T2 device means, and
     t_hat = depth (1 + alpha S / N2) x layer time + measurement time.
  2. Filter: devices with ESP_hat - margin >= tau.
  3. Choose the survivor with the earliest expected completion (the paper's E11 policy,
     `estimate_queue` in x1_contention.py): its queue's free time plus the job's QPU time.
  4. Slow stage: compile for the chosen device only and re-check the ESP with the actual
     gate counts; on failure exclude the device and retry, up to `max_retries` (the
     prototype's 3, scheduler/binding.py).
  5. Bind: the device's free time advances by the job's QPU time. FIFO queues, one job at
     a time per device.

Defaults from the paper and code: alpha = 0.28 (paper; the code fits 0.28-0.29),
k_swap = 3, tau = 0.7 (E11 / X1), margin = 0 (E3 estimate_filter), VF2 call limit 20,000,
r_gate rules cx (2.5, 0) and ecr / cz / rzz / other (2.5, 4) as (1q factor, extra 1q per
two-qubit gate).

Choices where the paper and code leave a value open, or where this environment differs:
- Single vendor: every device is an IBM fake backend, so the multi-vendor parts (tket for
  trapped ions, pricing, quotas, the learned per-device correction) do not apply.
- e1 averages the calibrated errors of the physical one-qubit gates (sx, x; rz is virtual
  and has error 0), e2 those of every two-qubit gate entry, e_ro of measure; T2 is the
  mean over qubits. Mean gate and measurement durations give the layer time.
- QPU time is the engine's own run time of the job on the device (`estimators.
  processing_time`); the paper uses its usage model on the transpiled circuit.
- The re-check uses the same formula (2) with the compiled circuit's own gate counts,
  depth and no estimated SWAPs (routing is done), against the same tau - margin. The
  paper re-validates "with the actual gate counts" but does not give the test.
- A job that no device passes is not dropped, which would favour this scheduler over
  the others on identical workloads: it goes to its highest-ESP_hat device instead and is
  listed in `below_threshold`. The paper would mark it unschedulable.

Notation in the code (`estimate_esp`, `esp`, `Appel._bind`):
    N1, N2, n, w    `stats.n1`, `stats.n2`, `circuit.num_qubits`, `stats.interaction[(u, v)]`
                    (`circuit_stats`, on the {u, cx} circuit)
    phi, d          `placement(stats, device)`, `device.distance`
    S, DN_2q        `swaps`, `added_2q`;  k_swap: `k_swap`;  r_gate: `r_gate` (`NATIVE_RULES`)
    e1, e2, e_ro    `device.e1`, `device.e2`, `device.e_ro`;  T2: `device.t2` (`device_telemetry`)
    t_hat           `depth * layer + device.t_meas`
    ESP_hat         `estimate_esp(...)`, per candidate device `predicted[m]`;
                    the re-check after compiling: `compiled_esp`
    tau, margin     `tau`, `margin`;  alpha: `alpha`
    QPU time        `service[m]`;  a device's free time: `free_at[m]`
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import rustworkx as rx
from qiskit import QuantumCircuit, transpile

from qsched.algorithms.common import queue_one_at_a_time
from qsched.algorithms.estimators import compile_alone, fits, is_calibrated, processing_time, representative_circuit
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.log import get_logger

logger = get_logger(__name__)

_SKIP = ("barrier", "measure", "reset", "delay")
_ONE_Q_PHYSICAL = ("sx", "x")
_TWO_Q = ("cx", "ecr", "cz", "rzz", "iswap")
# Native two-qubit gate -> (one-qubit factor, extra one-qubit gates per two-qubit gate)
NATIVE_RULES = {"cx": (2.5, 0.0), "ecr": (2.5, 4.0), "cz": (2.5, 4.0), "rzz": (2.5, 4.0)}
DEFAULT_RULE = (2.5, 4.0)
VF2_CALL_LIMIT = 20_000


@dataclass
class _Device:
    """Device-mean calibration and topology (the code's telemetry)."""

    e1: float
    e2: float
    e_ro: float
    t2: float
    t_1q: float
    t_2q: float
    t_meas: float
    native_2q: str
    graph: rx.PyGraph
    distance: np.ndarray
    all_to_all: bool


@dataclass
class _CircuitStats:
    n1: int
    n2: int
    num_qubits: int
    depth: int
    interaction: dict[tuple[int, int], int]


def _mean(values: Iterable[float | None]) -> float:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else 0.0


def device_telemetry(machine: MachineCharacteristic) -> _Device:
    """The device means Appel's formulas need (errors, durations, T2, coupling distances)."""
    backend = machine.quantum_machine
    target = backend.target

    def stats(names: Iterable[str]) -> tuple[float, float]:
        errors: list[float] = []
        durations: list[float | None] = []
        for name in names:
            if name not in target.operation_names:
                continue
            for properties in (target[name] or {}).values():
                if properties is None:
                    continue
                if properties.error is not None and 0 <= properties.error < 1:
                    errors.append(properties.error)
                durations.append(properties.duration)
        return _mean(errors), _mean(durations)

    e1, t_1q = stats(_ONE_Q_PHYSICAL)
    e2, t_2q = stats(_TWO_Q)
    e_ro, t_meas = stats(("measure",))
    t2 = _mean(getattr(qp, "t2", None) for qp in (target.qubit_properties or []))
    native = next((name for name in _TWO_Q if name in target.operation_names), "cx")

    graph = rx.PyGraph()
    graph.add_nodes_from(range(backend.num_qubits))
    edges = {tuple(sorted(edge)) for edge in backend.coupling_map.get_edges()}
    graph.add_edges_from_no_data(list(edges))
    distance = rx.distance_matrix(graph, null_value=np.inf)
    np.fill_diagonal(distance, 0.0)
    n = backend.num_qubits
    return _Device(e1, e2, e_ro, t2, t_1q, t_2q, t_meas, native, graph, distance, len(edges) == n * (n - 1) // 2)


def circuit_stats(circuit: QuantumCircuit) -> _CircuitStats:
    """Counts and interaction graph in the neutral {u, cx} basis (the code's circuit_stats)."""
    neutral = transpile(circuit, basis_gates=["u", "cx"], optimization_level=0)
    n1 = n2 = 0
    interaction: dict[tuple[int, int], int] = {}
    active: dict[int, int] = {}
    for instruction in neutral.data:
        if instruction.operation.name in _SKIP:
            continue
        qubits = [neutral.find_bit(q).index for q in instruction.qubits]
        for q in qubits:
            active.setdefault(q, len(active))
        if len(qubits) == 1:
            n1 += 1
        elif len(qubits) == 2:
            n2 += 1
            low, high = sorted(active[q] for q in qubits)
            pair = (low, high)
            interaction[pair] = interaction.get(pair, 0) + 1
    depth = neutral.depth(filter_function=lambda i: i.operation.name not in _SKIP)
    return _CircuitStats(n1, n2, max(len(active), 1), depth, interaction)


def placement(stats: _CircuitStats, device: _Device) -> list[int]:
    """phi: a VF2 subgraph embedding if one exists, else the code's greedy placement."""
    n = stats.num_qubits
    circuit_graph = rx.PyGraph()
    circuit_graph.add_nodes_from(range(n))
    circuit_graph.add_edges_from_no_data(list(stats.interaction))
    try:
        for mapping in rx.vf2_mapping(device.graph, circuit_graph, subgraph=True, induced=False, call_limit=VF2_CALL_LIMIT):
            phi = [0] * n
            for physical, logical in mapping.items():
                phi[logical] = physical
            return phi
    except Exception as err:  # the code swallows VF2 failures too; falls back to greedy placement
        logger.warning("Appel: VF2 embedding failed (%s: %s); using the greedy placement.", type(err).__name__, err)

    finite = np.where(np.isinf(device.distance), device.distance.shape[0], device.distance)
    weight = np.zeros((n, n))
    for (u, v), w in stats.interaction.items():
        weight[u, v] = weight[v, u] = w
    order = list(np.argsort(-weight.sum(axis=1), kind="stable"))
    free = set(range(finite.shape[0]))
    phi = [-1] * n
    placed: list[int] = []
    for q in order:
        neighbours = [p for p in placed if weight[q, p] > 0]
        if not placed:
            choice = int(np.argmin(finite.sum(axis=1)))
        elif not neighbours:
            choice = min(free, key=lambda p: finite[p, [phi[x] for x in placed]].min())
        else:
            choice = min(free, key=lambda p: sum(weight[q, x] * finite[p, phi[x]] for x in neighbours))
        phi[q] = choice
        free.discard(choice)
        placed.append(q)
    return phi


def esp(n1: float, n2: float, n_meas: int, duration: float, device: _Device) -> float:
    """Eq. (2): (1 - e1)^N1 (1 - e2)^N2 (1 - e_ro)^n exp(-t / T2)."""
    value = (1 - device.e1) ** n1 * (1 - device.e2) ** n2 * (1 - device.e_ro) ** n_meas
    if duration and device.t2:
        value *= math.exp(-duration / device.t2)
    return value


def estimate_esp(circuit: QuantumCircuit, device: _Device, alpha: float, k_swap: float = 3.0) -> float:
    """ESP_hat of a circuit on a device without transpiling it for the device."""
    stats = circuit_stats(circuit)
    phi = placement(stats, device)
    swaps = sum(w * max(0.0, device.distance[phi[u], phi[v]] - 1) for (u, v), w in stats.interaction.items())
    added_2q = (0.0 if device.all_to_all else k_swap) * swaps
    one_q_factor, extra = NATIVE_RULES.get(device.native_2q, DEFAULT_RULE)
    total = max(stats.n1 + stats.n2, 1)
    r_gate = max(1.0, (stats.n1 * one_q_factor + stats.n2 * (1 + extra)) / total)
    frac_2q = stats.n2 / total
    layer = frac_2q * device.t_2q + (1 - frac_2q) * device.t_1q
    depth = stats.depth * (1 + swaps / max(stats.n2, 1) * alpha)
    return esp(stats.n1 * r_gate, stats.n2 + alpha * added_2q, circuit.num_qubits, depth * layer + device.t_meas, device)


def compiled_esp(compiled: QuantumCircuit, num_qubits: int, machine: MachineCharacteristic, device: _Device) -> float:
    """Re-check: Eq. (2) with the compiled circuit's own counts and duration."""
    n1 = n2 = 0
    for instruction in compiled.data:
        name = instruction.operation.name
        if name in _SKIP or name == "rz":
            continue
        n1 += len(instruction.qubits) == 1
        n2 += len(instruction.qubits) == 2
    duration = float(compiled.estimate_duration(machine.quantum_machine.target, unit="s"))
    return esp(n1, n2, num_qubits, duration, device)


@register_algorithm("Appel")
class Appel:
    """Estimate-filter + earliest-completion placement with a compile-and-recheck stage."""

    def __init__(
        self,
        tau: float = 0.7,
        margin: float = 0.0,
        alpha: float = 0.28,
        k_swap: float = 3.0,
        recheck: bool = True,
        max_retries: int = 3,
    ) -> None:
        if not 0.0 <= tau <= 1.0:
            raise ValueError(f"tau must be in [0, 1], got {tau}.")
        if margin < 0 or max_retries < 0:
            raise ValueError("margin and max_retries must be non-negative.")
        self.tau, self.margin, self.alpha, self.k_swap = float(tau), float(margin), float(alpha), float(k_swap)
        self.recheck = bool(recheck)
        self.max_retries = int(max_retries)
        self.below_threshold: list[str] = []
        self.rejected_on_recheck: dict[str, list[str]] = {}
        self.estimates: dict[str, dict[str, float]] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Bind each job, in arrival order, to a device that passes the ESP filter (see module docstring)."""
        if not scheduler_job:
            return scheduler_job
        devices = {name: device_telemetry(m) for name, m in machines.items() if is_calibrated(m)}
        names = sorted(
            scheduler_job,
            key=lambda n: (scheduler_job[n].job_info.arrival_time or 0.0, list(scheduler_job).index(n)),
        )
        free_at = dict.fromkeys(machines, 0.0)
        assignment: dict[str, str] = {}
        self.below_threshold, self.rejected_on_recheck, self.estimates = [], {}, {}
        for name in names:
            info = scheduler_job[name].job_info
            circuit = representative_circuit(info)
            candidates = [m for m, machine in machines.items() if fits(info, machine)]
            if not candidates:
                raise ValueError(f"Appel: job '{name}' fits no QPU.")
            predicted = {
                m: estimate_esp(circuit, devices[m], self.alpha, self.k_swap) if m in devices else 1.0
                for m in candidates
            }
            service = {m: processing_time(info, machines[m]) for m in candidates}
            self.estimates[name] = predicted

            chosen = self._bind(name, info, circuit, candidates, predicted, service, free_at, machines, devices)
            assignment[name] = chosen
            free_at[chosen] += service[chosen]

        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job

    def _bind(
        self,
        name: str,
        info: JobInfo,
        circuit: QuantumCircuit,
        candidates: list[str],
        predicted: dict[str, float],
        service: dict[str, float],
        free_at: dict[str, float],
        machines: dict[str, MachineCharacteristic],
        devices: dict[str, _Device],
    ) -> str:
        """Filter, pick the earliest completion, compile and re-check; roll back on failure."""
        excluded: list[str] = []
        threshold = self.tau
        for _ in range(self.max_retries + 1):
            survivors = [m for m in candidates if m not in excluded and predicted[m] - self.margin >= threshold]
            if not survivors:
                break
            best = min(survivors, key=lambda m: (free_at[m] + service[m], candidates.index(m)))
            if not self.recheck or best not in devices:
                return best
            compiled = compile_alone(info, machines[best])
            if compiled_esp(compiled, circuit.num_qubits, machines[best], devices[best]) - self.margin >= threshold:
                return best
            excluded.append(best)
            self.rejected_on_recheck.setdefault(name, []).append(best)
        self.below_threshold.append(name)
        return max(candidates, key=lambda m: (predicted[m], -candidates.index(m)))
