"""QOS: estimator, compatibility-aware multi-programmer and formula-based scheduler.

After Giortamis et al., "QOS: A Quantum Operating System" (OSDI '25, arXiv:2406.19120)
and its code (github.com/TUM-DSE/QOS: qos/estimator/estimator.py,
qos/multiprogrammer/multiprogrammer.py, qos/scheduler/scheduler.py). The error
mitigator (qubit freezing, cutting, qubit reuse, ZNE) is left out, as the comparison
is between schedulers; the pipeline is estimator -> multi-programmer -> scheduler.

Estimator (Sec. 6): for every job and QPU it fits, the job compiled for the QPU and its
fidelity as the product of (1 - calibrated error) over every operation, readout
included. The QPUs a job fits, best fidelity first, form its "matching" list.

Multi-programmer (Sec. 7), on pairs of jobs whose best QPU is the same:
    u_eff = N_long / N_QPU + (D_short / D_long) (N_short / N_QPU)
    qc    = alpha u_eff + beta ER_b + gamma PA_b,   alpha, beta, gamma = 0.25, 0.25, 0.5
    bundle if qc >= 0.75 and the pair fits the QPU with a buffer of free qubits
N is a circuit's width, D its depth; "long" is the deeper circuit of the pair. ER and PA
are Supermarq's entanglement ratio (two-qubit gates / gates) and parallelism
(((gates / depth) - 1) / (width - 1)) on the job's own circuit. ER_b = (1 - ER_1)(1 - ER_2)
and PA_b = (1 - PA_1)(1 - PA_2), as in the code's get_matching_score (the paper's
printed beta ER_b would reward crosstalk-prone pairs). Pairs are taken most compatible
first, each job in at most one bundle (the code's max_bundle = 2).

Scheduler (Sec. 8, the code's _balanced_policy): units (bundles or single jobs) in FIFO
order; each walks its matching list and moves from candidate j to j + 1 while
    score = c (f_{j+1} / f_j - 1) - (1 - c) (t_{j+1} / t_j - 1) + b (u_{j+1} / u_j - 1) > 0
f is the estimated fidelity, t the QPU's queue wait plus 1 ns (the code's guard against
division by zero), u the unit's width over the QPU's qubits. c = b = 0.5, the
paper's default ("By default, c = beta = 0.5, which aims for balanced fidelity, waiting
times, and utilization", Sec. 8). The code's defaults differ (DEFAULT_FID_WEIGHT 0.7,
DEFAULT_UTIL_WEIGHT 0), and c = 0.7 is the setting the paper's Fig. 12a evaluates; set
fid_weight / util_weight to use those.

Choices where paper and code leave a value open, or where this environment differs:
- u_eff is in percent in the paper and the code, but is combined with ER and PA in
  [0, 1]; it is used here as a fraction. The code's effective_utilization mixes width
  and depth arguments; the paper's formula is used.
- Buffer zone: the paper keeps at least one free physical qubit between bundled
  circuits. The engine's composer places them itself, so the buffer is reserved as
  capacity: a pair needs width_1 + width_2 + `buffer_qubits` (1) <= QPU qubits.
- Restrict policy: bundled circuits are composed onto disjoint qubits, so the paper's
  layout-overlap check always passes and the re-evaluation fallback never triggers.
- A bundle's fidelity on a QPU is that of the two circuits compiled together as one
  (the estimator run on the bundled Qernel); its run time is the longer member's.
- Queue wait is the sum of the run times (`estimators.processing_time`) of units
  already placed on the QPU; the whole batch is known at t = 0.
- Crosstalk and decoherence enter no estimate: the code's default cost function
  (trivialConstFunction) has neither, and the fake backends have no crosstalk data.
- Execution: one unit at a time per QPU, FIFO; a bundle's jobs share a dispatch order,
  so the engine runs them as one composite batch.

Notation in the code:
    matching list     `_Unit.matching`: (QPU, fidelity, run seconds), best fidelity first
                      (`_estimate` for a job, `_bundle_matching` for a bundle)
    unit              `_Unit`: one job or a bundle of two (`names`, `width`)
    N, D, N_QPU       `num_qubits`, `depth()` of `long` / `short`, and `size` in `compatibility`
    u_eff, ER_b, PA_b `u_eff`, `er_b`, `pa_b`;  alpha, beta, gamma: same names
    qc                `compatibility(first, second, qpu)`; bundling threshold 0.75: `threshold`
    buffer            `buffer_qubits`
    c, b              `fid_weight`, `util_weight`
    f_j, t_j, u_j     `f1`/`f2`, `t1`/`t2` (queue wait + 1 ns), `u1`/`u2` in `score`;
                      queue wait per QPU: `wait[q]` (`_schedule`)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from qiskit import QuantumCircuit

from qsched.algorithms.common import queue_batches
from qsched.algorithms.estimators import (
    compile_jobs,
    estimated_fidelity,
    fits,
    is_calibrated,
    processing_time,
    representative_circuit,
    success_probability,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic

_NOT_GATES = ("barrier", "delay", "measure", "reset")


def entanglement_ratio(circuit: QuantumCircuit) -> float:
    """Supermarq entanglement ratio: two-qubit gates over all gates."""
    gates = [i for i in circuit.data if i.operation.name not in _NOT_GATES]
    if not gates:
        return 0.0
    return sum(len(i.qubits) == 2 for i in gates) / len(gates)


def parallelism(circuit: QuantumCircuit) -> float:
    """Supermarq parallelism: ((gates / depth) - 1) / (width - 1)."""
    gates = sum(i.operation.name not in _NOT_GATES for i in circuit.data)
    depth = circuit.depth(filter_function=lambda i: i.operation.name not in _NOT_GATES)
    if circuit.num_qubits < 2 or depth == 0:
        return 0.0
    return max(0.0, (gates / depth - 1) / (circuit.num_qubits - 1))


# A matching-list entry: (QPU, fidelity, run seconds)
_Match = tuple[str, float, float]


@dataclass
class _Unit:
    names: list[str]
    width: int
    matching: list[_Match]  # best fidelity first


@register_algorithm("QOS")
class QOS:
    """Multi-programming by compatibility, then QPU choice by fidelity vs waiting time."""

    def __init__(
        self,
        alpha: float = 0.25,
        beta: float = 0.25,
        gamma: float = 0.5,
        threshold: float = 0.75,
        buffer_qubits: int = 1,
        fid_weight: float = 0.5,
        util_weight: float = 0.5,
        multiprogramming: bool = True,
    ):
        if abs(alpha + beta + gamma - 1.0) > 1e-9:
            raise ValueError(f"alpha + beta + gamma must be 1, got {alpha + beta + gamma}.")
        if not 0.0 <= fid_weight <= 1.0:
            raise ValueError(f"fid_weight must be in [0, 1], got {fid_weight}.")
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.threshold = float(threshold)
        self.buffer_qubits = int(buffer_qubits)
        self.fid_weight = float(fid_weight)
        self.util_weight = float(util_weight)
        self.multiprogramming = bool(multiprogramming)
        self.bundles: list[tuple[str, str]] = []
        self.placement: dict[str, str] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Estimate, bundle compatible pairs, then route each unit along its matching list."""
        if not scheduler_job:
            return scheduler_job
        self._machines = machines
        self._jobs = scheduler_job
        names = sorted(
            scheduler_job,
            key=lambda n: (scheduler_job[n].job_info.arrival_time or 0.0, list(scheduler_job).index(n)),
        )
        matching = {name: self._estimate(name) for name in names}
        units = self._multiprogram(names, matching)
        queues = self._schedule(units)
        self._apply(queues)
        return scheduler_job

    # ------------------------------------------------------------------
    # Estimator
    # ------------------------------------------------------------------

    def _info(self, name: str) -> JobInfo:
        return self._jobs[name].job_info

    def _estimate(self, name: str) -> list[tuple[str, float, float]]:
        """Matching list of one job: (QPU, fidelity, run seconds), best fidelity first."""
        info = self._info(name)
        options = []
        for qpu, machine in self._machines.items():
            if not fits(info, machine):
                continue
            fidelity = estimated_fidelity(info, machine)
            options.append((qpu, fidelity, processing_time(info, machine)))
        if not options:
            raise ValueError(f"QOS: job '{name}' fits no QPU.")
        return sorted(options, key=lambda option: -option[1])

    def _bundle_matching(self, pair: list[str]) -> list[tuple[str, float, float]]:
        """Matching list of a bundle: QPUs it fits with its buffer, the pair compiled as one."""
        width = sum(self._width(n) for n in pair) + self.buffer_qubits
        options = []
        for qpu, machine in self._machines.items():
            if width > min(machine.capacity, getattr(machine.quantum_machine, "num_qubits", machine.capacity)):
                continue
            seconds = max(processing_time(self._info(n), machine) for n in pair)
            fidelity = 1.0
            if is_calibrated(machine):
                jobs = {n: self._single(n) for n in pair}
                fidelity = success_probability(compile_jobs(machine, jobs).transpiled_circuit, machine.quantum_machine.target)
            options.append((qpu, fidelity, seconds))
        return sorted(options, key=lambda option: -option[1])

    def _single(self, name: str) -> JobInfo:
        circuit = representative_circuit(self._info(name))
        return JobInfo(job_name=name, circuit=circuit, num_qubits=circuit.num_qubits)

    def _width(self, name: str) -> int:
        return representative_circuit(self._info(name)).num_qubits

    # ------------------------------------------------------------------
    # Multi-programmer
    # ------------------------------------------------------------------

    def compatibility(self, first: str, second: str, qpu: str) -> float:
        """qc of a pair on a QPU (Sec. 7.1)."""
        size = self._machines[qpu].capacity
        a, b = representative_circuit(self._info(first)), representative_circuit(self._info(second))
        long, short = (a, b) if a.depth() >= b.depth() else (b, a)
        u_eff = long.num_qubits / size + (short.depth() / max(long.depth(), 1)) * (short.num_qubits / size)
        er_b = (1 - entanglement_ratio(a)) * (1 - entanglement_ratio(b))
        pa_b = (1 - parallelism(a)) * (1 - parallelism(b))
        return self.alpha * u_eff + self.beta * er_b + self.gamma * pa_b

    def _multiprogram(self, names: list[str], matching: dict[str, list[_Match]]) -> list[_Unit]:
        """Bundle compatible pairs (most compatible first), then list the units in FIFO order."""
        bundled: dict[str, list[str]] = {}
        self.bundles = []
        if self.multiprogramming:
            position = {name: i for i, name in enumerate(names)}
            ranked = sorted(self._compatible_pairs(names, matching),
                            key=lambda c: (-c[0], position[c[1]], position[c[2]]))
            for _score, first, second in ranked:
                if first in bundled or second in bundled:
                    continue
                pair = [first, second]
                bundled[first] = bundled[second] = pair
                self.bundles.append((first, second))
        return self._units(names, bundled, matching)

    def _compatible_pairs(
        self, names: list[str], matching: dict[str, list[_Match]]
    ) -> list[tuple[float, str, str]]:
        """(qc, first, second) for pairs sharing a best QPU that fit it with the buffer and
        reach the threshold."""
        candidates: list[tuple[float, str, str]] = []
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                qpu = matching[first][0][0]
                if matching[second][0][0] != qpu:
                    continue
                capacity = self._machines[qpu].capacity
                if self._width(first) + self._width(second) + self.buffer_qubits > capacity:
                    continue
                score = self.compatibility(first, second, qpu)
                if score >= self.threshold:
                    candidates.append((score, first, second))
        return candidates

    def _units(
        self, names: list[str], bundled: dict[str, list[str]], matching: dict[str, list[_Match]]
    ) -> list[_Unit]:
        """One unit per bundle or unbundled job, at the position of its first job."""
        units: list[_Unit] = []
        seen: set[str] = set()
        for name in names:
            if name in seen:
                continue
            pair = bundled.get(name)
            if pair is None:
                units.append(_Unit([name], self._width(name), matching[name]))
                seen.add(name)
            else:
                units.append(_Unit(pair, sum(self._width(n) for n in pair), self._bundle_matching(pair)))
                seen.update(pair)
        return units

    # ------------------------------------------------------------------
    # Scheduler (balanced policy)
    # ------------------------------------------------------------------

    def score(self, current: _Match, candidate: _Match, wait: dict[str, float], width: int) -> float:
        """Gain of moving from the current matching entry to the next one."""
        (q1, f1, _), (q2, f2, _) = current, candidate
        t1, t2 = wait[q1] + 1e-9, wait[q2] + 1e-9
        u1, u2 = width / self._machines[q1].capacity, width / self._machines[q2].capacity
        return (
            self.fid_weight * (f2 / max(f1, 1e-12) - 1)
            - (1 - self.fid_weight) * (t2 / t1 - 1)
            + self.util_weight * (u2 / u1 - 1)
        )

    def _schedule(self, units: list[_Unit]) -> dict[str, list[_Unit]]:
        wait = dict.fromkeys(self._machines, 0.0)
        queues: dict[str, list[_Unit]] = {q: [] for q in self._machines}
        self.placement = {}
        for unit in units:
            chosen = unit.matching[-1]
            for current, candidate in pairwise(unit.matching):
                if self.score(current, candidate, wait, unit.width) <= 0:
                    chosen = current
                    break
            qpu, _, seconds = chosen
            queues[qpu].append(unit)
            wait[qpu] += seconds
            for name in unit.names:
                self.placement[name] = qpu
        return queues

    def _apply(self, queues: dict[str, list[_Unit]]) -> None:
        """Each unit (a job or a bundle) is one batch on its QPU, in queue order."""
        for qpu, units in queues.items():
            queue_batches(self._jobs, qpu, (unit.names for unit in units))
