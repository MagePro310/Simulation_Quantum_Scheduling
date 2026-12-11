"""SCIM_MILQ_Meta: scatter search over timeslot schedules, seeded by different cut choices.

After Seitz, Geiger, Mendl et al., "SCIM MILQ: An HPC Quantum Scheduler" (QCE 2024,
arXiv:2404.03512), Sec. V-A and Algorithm 1, and its prototype (github.com/qc-tum/milq,
branch classical-scheduling, src/scheduling/heuristics). The paper's second scheduler,
the RL agent, is not this class.

A schedule gives each machine an ordered list of timeslots ("buckets"); the jobs of one
timeslot run together, so their qubits must fit the machine. Algorithm 1:

    population <- InitializePopulation(J, M)        one FFD schedule per cut choice
    best <- SelectTopN(population, 1)
    repeat N times:
        new      <- GenerateNewSolutions(population)    swaps within / between machines
        improved <- ImproveSolutions(population)        worst machine -> shortest machine
        population <- population u new u improved
        population <- SelectTopN(population, k) u SelectMostDiverse(population, k)
        best <- the best feasible member, if strictly better
    cost  P_m = l(m) + max_i c_i rho_i alpha,  P_max = max_m P_m                (7), (8)
    c_i   completion time of job i on its machine                               (5), (6)
    d(S1, S2) = sum_m sum_{i in I_m} |b_i - b'_i| if i stays on m, else the larger
                number of timeslots of m in S1 and S2                          (9), (10)

Initialisation, as in the prototype: each partitioning scheme decides which root circuits
to cut into which sizes, the resulting jobs are first-fit-decreasing bin packed (MILQ's
baseline, so the search starts no worse than it), and that is one population member.
Schemes: greedy (cut only a circuit larger than every QPU), even (cut into pieces of the
mean QPU size), random (random sizes in [2, largest QPU]), choice (sizes of randomly
chosen QPUs) and fixed (pieces of `partition_size`, 10). The prototype's informed and
resource-optimal schemes, like greedy, cut only circuits larger than every QPU; here
PreSchedulePhase has already cut those, so the three give the same uncut schedule and
only greedy is kept. Moves never change a member's cuts; the cut choice of the best
schedule is the one generated (`SchedulingCutterHelper.cut_job`, the same cheapest
placement `estimate_cut` costed).

Moves (prototype): local search swaps two jobs between two random timeslots of one
machine, 5 x U{1, timeslots - 1} times per machine; diversification swaps two jobs
between random timeslots of two random machines, 5 x U{1, machines - 1} times. A swap
picks at random among the pairs that keep both timeslots within capacity; as the paper
describes, either side may be a dummy job, which turns the swap into a move.
Improvement pops a random timeslot of the machine with the highest P_m and puts each of
its jobs into the least-loaded timeslot of the machine with the lowest P_m (the whole
timeslot if that machine is empty); this may exceed capacity, which the paper allows.

Choices where the paper or prototype leaves a value open, or where this environment
differs:
- N = 100 iterations and k = 10 elite (and 10 diverse) solutions, the prototype's
  defaults; the paper gives none. Single process: the prototype splits N over CPU cores
  with independent populations, so one process running all N iterations searches at
  least as long. Seed 0.
- Objective: Eq. (7) with l(m) = 0 (offline batch, empty queues), alpha = 1 (Table III),
  rho_i the job's priority (1 if unset) and no hardware-preference term (the workload
  names no preferred machine, so sigma_i = 0, as the paper sets it). Eq. (7) takes the
  max over a machine's jobs; the prototype's `makespan_function` sums them, available as
  `aggregation="sum"`. With equal priorities the max form is the makespan.
- p(i, m): the engine's run time of the job on the machine (`estimators.
  processing_time`), not the Azure resource estimator. A planned subcircuit's time is
  its qubits' gates (cut gates dropped) compiled for the machine, x the plan's
  subexperiment count, since a subcircuit here runs all its subexperiments as one job;
  the paper's depth ratio (Eq. 3) would need the whole circuit's time on machines it
  does not fit. The prototype schedules every subexperiment as its own proxy; the engine
  cannot, so a subcircuit is one job.
- Completion times: a timeslot starts when the previous one on the machine ends and
  lasts as long as its longest job (the engine runs it as one composite circuit); a job
  completes at its timeslot's start plus its own time. Setup times are 0: the simulator
  has no reconfiguration cost (the prototype charges 1 or 10 units).
- Swapping whole timeslots: the prototype draws it with `randint(1)`, which is always 0,
  so it never happens; it is left out.
- Improvement: the prototype appends each job to the smallest timeslot of every machine
  in turn (duplicating it); the paper's text, one target machine, is followed.
- The best solution is only replaced by a feasible one; elite and diverse members may be
  infeasible, as in the paper.
- A cut over `scheduling.max_subexperiments` leaves the job whole in that scheme.

Notation in the code:
    job i        a proxy id `pid`: `self.proxies[pid]`, a whole job or a planned subcircuit
    p(i, m)      `_Proxy.times[m]` (`_time(pid, m)`), None where i does not fit m
    rho_i        `_Proxy.priority`;  alpha: `alpha`;  depth ratio (Eq. 3): `_Proxy.depth_ratio`
    schedule     `_Schedule.machines[m][b]`: the proxy ids of timeslot b on machine m
    c_i          `start + t` in `cost`;  P_m, P_max: `cost(schedule)` -> (P_max, [P_m])
    l(m)         not represented: always 0
    b_i, d       timeslot index `slot_index` and distance (Eqs. 9-10) in `_most_diverse`
    N, k         `num_iterations`, `num_elite_solutions`
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit

from qsched.algorithms.common import queue_batches
from qsched.algorithms.estimators import fits, processing_time
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting.cutter_pipeline import _label_name
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

SCHEMES = ("greedy", "even", "random", "choice", "fixed")
AGGREGATIONS = ("max", "sum")


@dataclass(frozen=True)
class _Proxy:
    """One schedulable job: a whole input job or a planned subcircuit of a root job."""

    name: str
    width: int
    times: tuple[float | None, ...]  # p(i, m) per machine, None where it does not fit
    priority: float
    root: str  # the input job it comes from (itself if whole)
    depth_ratio: float = 1.0  # depth of the piece / depth of the root circuit (Eq. 3)


@dataclass
class _Bin:
    """One bin of MILQ's first-fit decreasing: a timeslot of one machine while it is filled."""

    index: int  # row of bins it belongs to (its timeslot position)
    machine: int
    free: int  # qubits still free
    jobs: list[int] = field(default_factory=list)  # proxy ids


@dataclass
class _Schedule:
    variant: int  # index of the cut choice it was initialised with
    machines: list[list[list[int]]]  # machine -> timeslots -> proxy ids

    def copy(self) -> _Schedule:
        return _Schedule(self.variant, [[list(slot) for slot in slots] for slots in self.machines])

    def key(self) -> tuple:
        # Proxy ids already encode the cut choice; variants with equal cuts share one index
        return tuple(tuple(tuple(sorted(slot)) for slot in slots) for slots in self.machines)

    def prune(self) -> _Schedule:
        self.machines = [[slot for slot in slots if slot] for slots in self.machines]
        return self


@register_algorithm("SCIM_MILQ_Meta")
class SCIM_MILQ_Meta:
    """Scatter search over cut-seeded timeslot schedules (SCIM MILQ, QCE 2024)."""

    def __init__(
        self,
        num_iterations: int = 100,
        num_elite_solutions: int = 10,
        swap_factor: int = 5,
        alpha: float = 1.0,
        aggregation: str = "max",
        schemes: tuple[str, ...] | list[str] = SCHEMES,
        partition_size: int = 10,
        seed: int = 0,
    ):
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got '{aggregation}'.")
        unknown = set(schemes) - set(SCHEMES)
        if unknown or not schemes:
            raise ValueError(f"schemes must be a non-empty subset of {SCHEMES}, got {list(schemes)}.")
        if num_iterations < 0 or num_elite_solutions < 1 or swap_factor < 1 or partition_size < 2:
            raise ValueError("num_iterations >= 0, num_elite_solutions >= 1, swap_factor >= 1, partition_size >= 2.")
        self.num_iterations = int(num_iterations)
        self.num_elite_solutions = int(num_elite_solutions)
        self.swap_factor = int(swap_factor)
        self.alpha = float(alpha)
        self.aggregation = aggregation
        self.schemes = tuple(schemes)
        self.partition_size = int(partition_size)
        self.seed = int(seed)
        self.initial_costs: dict[str, float] = {}
        self.history: list[float] = []
        self.best_cost: float | None = None
        self.best_scheme: str | None = None
        self.cuts: dict[str, list[int]] = {}

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Scatter search from the cut-seeded FFD population; run the best schedule's timeslots."""
        if not scheduler_job:
            return scheduler_job
        self._setup(machines)
        population = self._initialise(scheduler_job, machines)
        best = self._best_feasible(population)
        if best is None:
            raise RuntimeError("SCIM_MILQ_Meta: no initial schedule fits the machines.")
        best_cost = self.cost(best)[0]
        self.history = [best_cost]

        for _ in range(self.num_iterations):
            new = self._local_search(population) + self._diversify(population)
            improved = self._improve(population)
            population = self._unique(population + improved + new)
            elite = sorted(population, key=lambda s: self.cost(s)[0])[: self.num_elite_solutions]
            population = self._unique(elite + self._most_diverse(population, self.num_elite_solutions))
            current = self._best_feasible(population)
            if current is not None and self.cost(current)[0] < best_cost:
                best, best_cost = current, self.cost(current)[0]
            self.history.append(best_cost)

        self.best_cost = best_cost
        self.best_scheme, cuts = self._variants[best.variant]
        return self._apply(scheduler_job, best, cuts)

    # ------------------------------------------------------------------
    # Initialisation: one FFD schedule per cut choice
    # ------------------------------------------------------------------

    def _setup(self, machines: dict[str, MachineCharacteristic]) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._machine_names = list(machines)
        self._capacity = [self._width_limit(machines[m]) for m in self._machine_names]
        self.proxies: list[_Proxy] = []
        self._proxy_ids: dict[tuple, int] = {}
        self._variants: list[tuple[str, dict[str, list[int]]]] = []
        self._plans: dict[tuple[str, tuple[int, ...]], list[int] | None] = {}

    @staticmethod
    def _width_limit(machine: MachineCharacteristic) -> int:
        backend_width = getattr(machine.quantum_machine, "num_qubits", machine.capacity)
        return min(machine.capacity, backend_width)

    def _initialise(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]) -> list[_Schedule]:
        whole = {name: self._whole_proxy(name, job.job_info, machines) for name, job in scheduler_job.items()}
        population = []
        self.initial_costs = {}
        for scheme in self.schemes:
            cuts: dict[str, list[int]] = {}
            proxies: list[int] = []
            for name, job in scheduler_job.items():
                sizes = self._sizes(scheme, job)
                pieces = None if sizes is None else self.plan_pieces(name, job, sizes, machines)
                if sizes is None or pieces is None:
                    proxies.append(whole[name])
                else:
                    cuts[name] = list(sizes)
                    proxies.extend(pieces)
            variant = next((i for i, (_, other) in enumerate(self._variants) if other == cuts), None)
            if variant is None:
                self._variants.append((scheme, cuts))
                variant = len(self._variants) - 1
            schedule = _Schedule(variant, self._first_fit_decreasing(proxies))
            self.initial_costs[scheme] = self.cost(schedule)[0]
            population.append(schedule)
        return self._unique(population)

    def _register(self, key: tuple, proxy: _Proxy) -> int:
        if key not in self._proxy_ids:
            self._proxy_ids[key] = len(self.proxies)
            self.proxies.append(proxy)
        return self._proxy_ids[key]

    def _whole_proxy(self, name: str, info: JobInfo, machines: dict[str, MachineCharacteristic]) -> int:
        times = tuple(processing_time(info, machines[m]) if fits(info, machines[m]) else None for m in self._machine_names)
        if all(t is None for t in times):
            raise ValueError(f"SCIM_MILQ_Meta: job '{name}' fits no machine.")
        width = info.width
        return self._register((name,), _Proxy(name, width, times, float(info.priority or 1), name))

    def _sizes(self, scheme: str, job: SchedulerJobInfo) -> list[int] | None:
        """Piece sizes the scheme gives the job (the prototype's partitioning), None for whole."""
        info = job.job_info
        if not SchedulingCutterHelper.can_cut(job):
            return None
        n = info.width
        largest = max(self._capacity)
        if scheme == "greedy":
            sizes = self._big_to_small(n) if n > largest else [n]
        elif scheme == "even":
            sizes = self._fixed(n, sum(self._capacity) // len(self._capacity))
        elif scheme == "fixed":
            sizes = self._fixed(n, self.partition_size)
        elif scheme == "random":
            sizes = [n] if n <= 3 else self._draw(n, lambda: int(self._rng.integers(2, largest + 1)))
        else:  # choice
            sizes = self._draw(n, lambda: int(self._rng.choice(self._capacity)))
        if len(sizes) < 2 or min(sizes) < 1 or max(sizes) > largest:
            return None
        return sizes

    def _big_to_small(self, n: int) -> list[int]:
        sizes, remaining = [], n
        for capacity in sorted(self._capacity, reverse=True):
            take = min(remaining, capacity)
            if remaining - take == 1:
                take -= 1  # never leave a single qubit
            sizes.append(take)
            remaining -= take
            if remaining == 0:
                return sizes
        return [n]

    @staticmethod
    def _fixed(n: int, size: int) -> list[int]:
        if size < 2 or n <= size:
            return [n]
        sizes = [size] * (n // size) + ([n % size] if n % size else [])
        if sizes[-1] == 1:
            sizes[-1], sizes[-2] = 2, sizes[-2] - 1
        return sizes

    @staticmethod
    def _draw(n: int, draw: Callable[[], int]) -> list[int]:
        sizes, remaining = [], n
        while remaining > 0:
            take = min(remaining, draw())
            if remaining - take == 1:
                take -= 1
            if take < 1:
                take = remaining
            sizes.append(take)
            remaining -= take
        return sizes

    def plan_pieces(self, name: str, job: SchedulerJobInfo, sizes: list[int], machines: dict[str, MachineCharacteristic]) -> list[int] | None:
        """Proxy ids of the job cut into `sizes`, planned once per (job, sizes); None if that cut is unusable."""
        key = (name, tuple(sizes))
        if key not in self._plans:
            self._plans[key] = self._build_pieces(name, job, sizes, machines)
        return self._plans[key]

    def _build_pieces(self, name: str, job: SchedulerJobInfo, sizes: list[int], machines: dict[str, MachineCharacteristic]) -> list[int] | None:
        """Proxies of the cheapest cut into these sizes, or None if it can't be cut within budget."""
        plan = SchedulingCutterHelper.estimate_cut(job, sizes)
        if plan is None or not SchedulingCutterHelper.within_budget(plan):
            return None
        info = job.job_info
        runs = max(plan.num_subexperiments, 1)
        whole_depth = max(_restrict(info.require_circuit(), list(range(len(plan.labels)))).depth(), 1)
        pieces = []
        for index in range(len(sizes)):
            qubits = [q for q, label in enumerate(plan.labels) if label == index]
            piece_name = f"{name}_sub_{_label_name(index)}"
            piece_circuit = _restrict(info.require_circuit(), qubits)
            piece = JobInfo(job_name=piece_name, circuit=piece_circuit, num_qubits=len(qubits), shots=info.shots)
            times = tuple(
                processing_time(piece, machines[m]) * runs if fits(piece, machines[m]) else None
                for m in self._machine_names
            )
            if all(t is None for t in times):
                return None
            ratio = piece_circuit.depth() / whole_depth
            proxy = _Proxy(piece_name, len(qubits), times, float(info.priority or 1), name, ratio)
            pieces.append(self._register((name, tuple(sizes), index), proxy))
        return pieces

    def _first_fit_decreasing(self, proxies: list[int]) -> list[list[list[int]]]:
        """MILQ's bin packing: one bin per machine per index, a new row of bins when none fits."""
        bins = [_Bin(0, m, c) for m, c in enumerate(self._capacity)]
        rows = 1
        for pid in sorted(proxies, key=lambda p: -self.proxies[p].width):
            width = self.proxies[pid].width
            target = next((b for b in bins if b.free >= width), None)
            if target is None:
                new_row = [_Bin(rows, m, c) for m, c in enumerate(self._capacity)]
                rows += 1
                bins.extend(new_row)
                target = next(b for b in new_row if b.free >= width)
            target.jobs.append(pid)
            target.free -= width
        machines: list[list[list[int]]] = [[] for _ in self._capacity]
        for b in sorted(bins, key=lambda b: b.index):
            if b.jobs:
                machines[b.machine].append(b.jobs)
        return machines

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _time(self, pid: int, m: int) -> float:
        times = self.proxies[pid].times
        value = times[m]
        if value is not None:
            return value
        return max(t for t in times if t is not None)  # infeasible placement; only for ranking

    def cost(self, schedule: _Schedule) -> tuple[float, list[float]]:
        """P_max and P_m (Eqs. 5-8): timeslots back to back, each as long as its longest job."""
        per_machine = []
        for m, slots in enumerate(schedule.machines):
            start, total = 0.0, 0.0
            for slot in slots:
                times = [self._time(pid, m) for pid in slot]
                for pid, t in zip(slot, times, strict=True):
                    value = (start + t) * self.proxies[pid].priority * self.alpha
                    total = total + value if self.aggregation == "sum" else max(total, value)
                start += max(times, default=0.0)
            per_machine.append(total)
        return max(per_machine), per_machine

    def _load(self, slot: list[int]) -> int:
        return sum(self.proxies[pid].width for pid in slot)

    def is_feasible(self, schedule: _Schedule) -> bool:
        """Whether every timeslot fits its machine's capacity."""
        return all(self._load(slot) <= self._capacity[m] for m, slots in enumerate(schedule.machines) for slot in slots)

    def _best_feasible(self, population: list[_Schedule]) -> _Schedule | None:
        feasible = [s for s in population if self.is_feasible(s)]
        return min(feasible, key=lambda s: self.cost(s)[0]) if feasible else None

    @staticmethod
    def _unique(schedules: list[_Schedule]) -> list[_Schedule]:
        seen, result = set(), []
        for schedule in schedules:
            key = schedule.key()
            if key not in seen:
                seen.add(key)
                result.append(schedule)
        return result

    def _most_diverse(self, population: list[_Schedule], count: int) -> list[_Schedule]:
        """Members with the largest summed distance (Eqs. 9-10) to the rest of the population."""
        size, num_machines = len(population), len(self._capacity)
        machine = np.full((size, len(self.proxies)), -1)
        slot_index = np.zeros((size, len(self.proxies)), dtype=int)
        slots = np.zeros((size, num_machines), dtype=int)
        for s, schedule in enumerate(population):
            for m, machine_slots in enumerate(schedule.machines):
                slots[s, m] = len(machine_slots)
                for b, slot in enumerate(machine_slots):
                    machine[s, slot] = m
                    slot_index[s, slot] = b
        present = machine >= 0
        ma, mb = machine[:, None, :], machine[None, :, :]
        same = (ma == mb) & present[:, None, :]
        shift = np.abs(slot_index[:, None, :] - slot_index[None, :, :])
        larger = np.maximum(slots[:, None, :], slots[None, :, :])  # (S, S, M)
        lookup = np.broadcast_to(np.where(present, machine, 0)[:, None, :], (size, size, machine.shape[1]))
        moved = np.take_along_axis(larger, lookup, axis=2)
        distance = np.where(same, shift, np.where(present[:, None, :], moved, 0)).sum(axis=2)
        totals = distance.sum(axis=1)  # the diagonal is 0
        order = np.argsort(totals, kind="stable")
        return [population[i] for i in order[-count:]]

    # ------------------------------------------------------------------
    # Moves
    # ------------------------------------------------------------------

    def _swap(self, slot1: list[int], slot2: list[int], capacity1: int, capacity2: int) -> None:
        """Swap a random pair that keeps both timeslots within capacity; None is the dummy job."""
        if slot1 is slot2:
            return
        load1, load2 = self._load(slot1), self._load(slot2)
        width = lambda pid: 0 if pid is None else self.proxies[pid].width
        candidates = [
            (i, j)
            for i, a in enumerate(slot1 + [None])
            for j, b in enumerate(slot2 + [None])
            if (a is not None or b is not None)
            and load1 - width(a) + width(b) <= capacity1
            and load2 - width(b) + width(a) <= capacity2
        ]
        if not candidates:
            return
        i, j = candidates[int(self._rng.integers(len(candidates)))]
        a = slot1[i] if i < len(slot1) else None
        b = slot2[j] if j < len(slot2) else None
        if a is not None:
            slot1.remove(a)
            slot2.append(a)
        if b is not None:
            slot2.remove(b)
            slot1.append(b)

    def _local_search(self, population: list[_Schedule]) -> list[_Schedule]:
        """Swaps between timeslots of the same machine."""
        result = []
        for original in population:
            schedule = original.copy()
            for m, slots in enumerate(schedule.machines):
                if not slots:
                    continue
                swaps = self.swap_factor * (int(self._rng.integers(1, len(slots))) if len(slots) > 1 else 1)
                for _ in range(swaps):
                    i, j = self._rng.choice(len(slots), 2)
                    self._swap(slots[i], slots[j], self._capacity[m], self._capacity[m])
            result.append(schedule.prune())
        return result

    def _diversify(self, population: list[_Schedule]) -> list[_Schedule]:
        """Swaps between timeslots of two machines."""
        result = []
        num_machines = len(self._capacity)
        for original in population:
            schedule = original.copy()
            swaps = self.swap_factor * (int(self._rng.integers(1, num_machines)) if num_machines > 1 else 1)
            for _ in range(swaps):
                m1, m2 = self._rng.choice(num_machines, 2)
                slots1, slots2 = schedule.machines[m1], schedule.machines[m2]
                if not slots1 or not slots2:
                    continue
                slot1 = slots1[int(self._rng.integers(len(slots1)))]
                slot2 = slots2[int(self._rng.integers(len(slots2)))]
                self._swap(slot1, slot2, self._capacity[m1], self._capacity[m2])
                schedule.prune()
            result.append(schedule.prune())
        return result

    def _improve(self, population: list[_Schedule]) -> list[_Schedule]:
        """A random timeslot of the longest machine goes to the shortest machine (may overfill)."""
        result = []
        for original in population:
            if len(original.machines) < 2:
                continue
            schedule = original.copy()
            _, per_machine = self.cost(schedule)
            worst = int(np.argmax(per_machine))
            if not schedule.machines[worst]:
                continue
            target = min((m for m in range(len(per_machine)) if m != worst), key=lambda m: per_machine[m])
            slot = schedule.machines[worst].pop(int(self._rng.integers(len(schedule.machines[worst]))))
            if not schedule.machines[target]:
                schedule.machines[target].append(slot)
            else:
                for pid in slot:
                    min(schedule.machines[target], key=self._load).append(pid)
            result.append(schedule.prune())
        return result

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

    def _apply(self, scheduler_job: dict[str, SchedulerJobInfo], best: _Schedule, cuts: dict[str, list[int]]) -> dict[str, SchedulerJobInfo]:
        """Generate the chosen cuts, then one batch per timeslot, in order, behind a barrier."""
        best = best.copy().prune()
        self.cuts = {name: list(sizes) for name, sizes in cuts.items()}
        result: dict[str, SchedulerJobInfo] = {}
        for name, job in scheduler_job.items():
            if name not in cuts:
                result[name] = job
                continue
            children = SchedulingCutterHelper.cut_job(job, cuts[name])
            expected = {f"{name}_sub_{_label_name(i)}" for i in range(len(cuts[name]))}
            if set(children) != expected:
                raise RuntimeError(f"SCIM_MILQ_Meta: cut of '{name}' gave {sorted(children)}, planned {sorted(expected)}.")
            result.update(children)

        for m, slots in enumerate(best.machines):
            batches = ([self.proxies[pid].name for pid in slot] for slot in slots)
            queue_batches(result, self._machine_names[m], batches)
        return result


def _restrict(circuit: QuantumCircuit, qubits: list[int]) -> QuantumCircuit:
    """The gates acting only on these qubits (a cut gate is dropped), measured at the end."""
    position = {q: i for i, q in enumerate(qubits)}
    piece = QuantumCircuit(len(qubits))
    for instruction in circuit.data:
        if instruction.operation.name in ("measure", "barrier") or instruction.clbits:
            continue
        indices = [circuit.find_bit(q).index for q in instruction.qubits]
        if all(i in position for i in indices):
            piece.append(instruction.operation, [position[i] for i in indices])
    piece.measure_all()
    return piece
