"""QOS: estimator, compatibility-aware multi-programmer and formula-based scheduler.

After Giortamis et al., "QOS: A Quantum Operating System" (OSDI '25, arXiv:2406.19120)
and its code (github.com/TUM-DSE/QOS: qos/estimator/estimator.py,
qos/multiprogrammer/multiprogrammer.py, qos/scheduler/scheduler.py). The error
mitigator (qubit freezing, cutting, qubit reuse, ZNE) is left out, as the comparison
is between schedulers; the pipeline is estimator -> multi-programmer -> scheduler.

Estimator (Sec. 6): for every job and QPU it fits, the job compiled for the QPU and its
fidelity as the product of (1 - calibrated error) over every operation, readout
included. The job's qubits are placed as the code does, with mapomatic
(`placement.best_placement`). The QPUs a job fits, best fidelity first, form its "matching"
list.

Multi-programmer (Sec. 7), on pairs of jobs whose best QPU is the same:
    u_eff = N_long / N_QPU + (D_short / D_long) (N_short / N_QPU)
    qc    = alpha u_eff + beta ER_b + gamma PA_b,   alpha, beta, gamma = 0.25, 0.25, 0.5
    bundle if qc >= 0.75 and the policies below find qubits for both
N is a circuit's width, D its depth; "long" is the deeper circuit of the pair. ER and PA
are Supermarq's entanglement ratio (two-qubit gates / gates) and parallelism
(((gates / depth) - 1) / (width - 1)) on the job's own circuit. ER_b = (1 - ER_1)(1 - ER_2)
and PA_b = (1 - PA_1)(1 - PA_2), as in the code's get_matching_score (the paper's
printed beta ER_b would reward crosstalk-prone pairs). Pairs are taken most compatible
first, each job in at most one bundle (the code's max_bundle = 2).

Policies (Sec. 7.2). Between two bundled circuits "at least one hardware qubit [...] must be
free", a buffer against crosstalk:
    restrict        the placements the estimator gave the two jobs leave the buffer: bundle
                    them as they are;
    re-evaluation   otherwise place both again and estimate them; bundle if neither job's
                    fidelity is more than epsilon below its fidelity alone.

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
- Buffer zone: "any two bundled Qernels" have one, so the re-evaluated placements must leave
  it too: among the pairs of connected regions with at least `buffer_qubits` (1) qubits on the
  shortest path between them, the one with the highest product of the two fidelities is taken
  (`placement.region_placements`). A QPU without such a pair hosts no bundle. The five-qubit
  T-shaped machines have none, whatever the jobs. The code's overlap check ignores the buffer.
- epsilon: the paper gives no value and the code leaves the policy unfinished. 0.1 is what the
  paper calls "an acceptable fidelity penalty (< 10%) compared to solo execution" (Sec. 9.4).
- `qubit_placement=False` leaves every layout to the compiler, to measure what choosing it is
  worth; the buffer is then only capacity: width_1 + width_2 + `buffer_qubits` <= QPU qubits.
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
    buffer, epsilon   `buffer_qubits`, `epsilon`;  both policies: `_bundle_placements`
    c, b              `fid_weight`, `util_weight`
    f_j, t_j, u_j     `f1`/`f2`, `t1`/`t2` (queue wait + 1 ns), `u1`/`u2` in `score`;
                      queue wait per QPU: `wait[q]` (`_schedule`)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from qiskit import QuantumCircuit

from qsched.algorithms.common import arrival_order, queue_batches
from qsched.algorithms.estimators import (
    compile_jobs,
    estimated_fidelity,
    fitting_machines,
    is_calibrated,
    processing_time,
    representative_circuit,
    representative_job,
    success_probability,
)
from qsched.algorithms.placement import Device, Placement, best_placement, region_placements
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.utils.circuits import NON_GATES


def entanglement_ratio(circuit: QuantumCircuit) -> float:
    """Supermarq entanglement ratio: two-qubit gates over all gates."""
    gates = [i for i in circuit.data if i.operation.name not in NON_GATES]
    if not gates:
        return 0.0
    return sum(len(i.qubits) == 2 for i in gates) / len(gates)


def parallelism(circuit: QuantumCircuit) -> float:
    """Supermarq parallelism: ((gates / depth) - 1) / (width - 1)."""
    gates = sum(i.operation.name not in NON_GATES for i in circuit.data)
    depth = circuit.depth(filter_function=lambda i: i.operation.name not in NON_GATES)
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
        epsilon: float = 0.1,
        qubit_placement: bool = True,
    ):
        if abs(alpha + beta + gamma - 1.0) > 1e-9:
            raise ValueError(f"alpha + beta + gamma must be 1, got {alpha + beta + gamma}.")
        if not 0.0 <= fid_weight <= 1.0:
            raise ValueError(f"fid_weight must be in [0, 1], got {fid_weight}.")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}.")
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.threshold = float(threshold)
        self.buffer_qubits = int(buffer_qubits)
        self.fid_weight = float(fid_weight)
        self.util_weight = float(util_weight)
        self.multiprogramming = bool(multiprogramming)
        self.epsilon = float(epsilon)
        self.qubit_placement = bool(qubit_placement)
        self.bundles: list[tuple[str, str]] = []
        self.placement: dict[str, str] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Estimate, bundle compatible pairs, then route each unit along its matching list."""
        self._machines = machines
        self._jobs = scheduler_job
        self._devices = Device.of(machines) if self.qubit_placement else {}
        self._alone: dict[tuple[str, str], Placement] = {}               # (job, QPU), from the estimator
        self._regions: dict[tuple[str, str], list[Placement]] = {}       # (job, QPU), for re-evaluation
        self._together: dict[tuple[str, str, str], tuple[Placement, Placement] | None] = {}   # (job, job, QPU)
        names = arrival_order(scheduler_job)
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
        for qpu in fitting_machines(name, self._jobs[name], self._machines, "QOS"):
            machine = self._machines[qpu]
            if qpu in self._devices:
                placement = self._alone[name, qpu] = best_placement(info, self._devices[qpu])
                options.append((qpu, placement.fidelity, processing_time(info, machine, compiled=placement.compiled)))
            else:
                options.append((qpu, estimated_fidelity(info, machine), processing_time(info, machine)))
        return sorted(options, key=lambda option: -option[1])

    def _bundle_matching(self, pair: list[str]) -> list[tuple[str, float, float]]:
        """Matching list of a bundle: QPUs it fits with its buffer, the pair compiled as one."""
        width = sum(self._width(n) for n in pair) + self.buffer_qubits
        options = []
        for qpu, machine in self._machines.items():
            if width > machine.usable_qubits:
                continue
            placements = self._bundle_placements(pair, qpu)
            if qpu in self._devices and placements is None:
                continue
            compiled = [p.compiled for p in placements] if placements else [None, None]
            seconds = max(processing_time(self._info(n), machine, compiled=c) for n, c in zip(pair, compiled, strict=True))
            fidelity = 1.0
            if is_calibrated(machine):
                jobs = {n: representative_job(self._info(n)) for n in pair}
                layout = [q for p in placements for q in p.layout] if placements else None
                bundle = compile_jobs(machine, jobs, layout).transpiled_circuit
                fidelity = success_probability(bundle, machine.quantum_machine.target)
            options.append((qpu, fidelity, seconds))
        return sorted(options, key=lambda option: -option[1])

    def _bundle_placements(self, pair: list[str], qpu: str) -> tuple[Placement, Placement] | None:
        """Where the pair's two jobs go on a QPU (restrict, else re-evaluation policy); None if nowhere."""
        if qpu not in self._devices:
            return None
        first, second = pair
        key = (first, second, qpu)
        if key not in self._together:
            alone = (self._alone[first, qpu], self._alone[second, qpu])
            self._together[key] = alone if self._apart(*alone, qpu) else self._re_evaluate(first, second, qpu)
        return self._together[key]

    def _apart(self, one: Placement, other: Placement, qpu: str) -> bool:
        """True if the buffer lies between the two placements."""
        return self._devices[qpu].separation(one.qubits, other.qubits) >= self.buffer_qubits

    def _re_evaluate(self, first: str, second: str, qpu: str) -> tuple[Placement, Placement] | None:
        """The best two placements with the buffer between them, if both jobs stay within epsilon."""
        for name in (first, second):
            if (name, qpu) not in self._regions:
                self._regions[name, qpu] = region_placements(self._info(name), self._devices[qpu])
        options = [
            (one, other) for one in self._regions[first, qpu] for other in self._regions[second, qpu]
            if self._apart(one, other, qpu)
        ]
        if not options:
            return None
        best = max(options, key=lambda option: option[0].fidelity * option[1].fidelity)
        lost = any(
            placement.fidelity < (1 - self.epsilon) * self._alone[name, qpu].fidelity
            for name, placement in zip((first, second), best, strict=True)
        )
        return None if lost else best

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
                best_qpu = matching[first][0][0]
                if best_qpu in self._devices and self._bundle_placements(pair, best_qpu) is None:
                    continue   # no qubits for both: on to the next most compatible pair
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
        """Each unit (a job or a bundle) is one batch on its QPU, in queue order, on the qubits found for it."""
        for qpu, units in queues.items():
            queue_batches(self._jobs, qpu, (unit.names for unit in units))
            if qpu not in self._devices:
                continue
            for unit in units:
                placements = (self._bundle_placements(unit.names, qpu) if len(unit.names) == 2
                              else (self._alone[unit.names[0], qpu],))
                for name, placement in zip(unit.names, placements or (), strict=True):
                    self._jobs[name].initial_layout = placement.layout
