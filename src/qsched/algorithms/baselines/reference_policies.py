"""Baseline policies (analysis group `baseline_policies`): the simple policies the reimplemented papers compare against.

None is a contribution of its own. They are here so the benchmark can check each paper's
claim against its own baseline on the same workloads (planned_pairs in experiments/analysis.yaml).
SEF and FDF come from a paper that is not reimplemented (QFOR, arXiv:2508.04974); they stay as
the two policies that choose a machine by one device property alone:

- Greedy: the fitting machine that frees up first. QuFlex's Sequential Round Robin
  ("next job to the next available computer") is this rule. Qonductor's FCFS is mapped to it
  too, but that paper does not say how FCFS picks a machine (docs/algorithms.md).
- Random: a fitting machine drawn uniformly (QCOEM; seeded by `seed`).
- RoundRobin: machines in cyclic order, skipping one the job doesn't fit (QCOEM,
  FidelityGNN's w = 0).
- ParallelRoundRobin (QuFlex): the next idle machine gets as many queued jobs as fit
  within 75% of its qubits, run together as one batch.
- BestFidelity: the machine with the highest estimated success probability of the job,
  ignoring load: FidelityGNN's Oracle, NoTaDS's "whole
  circuit on the best device".
- SEF (Smallest Error First): the machine with the lowest average gate error, whatever
  the job.
- FDF (Fastest Duration First): the machine with the shortest average gate time.

All take jobs in arrival, then input, order and consider only machines a job fits. All
but ParallelRoundRobin run each machine's queue one job at a time (FIFO, no
multi-programming). Run times are the engine's (`estimators.processing_time`); ties go to
the machine listed first. The papers define most of these in one sentence; where they
leave something open, the choices are noted at each class.
"""

from __future__ import annotations

import math
import random
from typing import Any

from qsched.algorithms.baselines.qucloud_mapping import hierarchy_tree, map_workload
from qsched.algorithms.common import arrival_order, merge_dependencies, queue_one_at_a_time, round_robin
from qsched.algorithms.estimators import (
    compile_alone,
    estimated_fidelity,
    fits,
    fitting_machines,
    is_calibrated,
    per_job_success_probability,
    processing_time,
    representative_circuit,
    representative_job,
)
from qsched.algorithms.placement import Device, placed
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.utils.circuits import NON_GATES


@register_algorithm("Greedy")
class Greedy:
    """Earliest-free fitting machine, FIFO, one job at a time per machine."""

    def __init__(self) -> None:
        self.decisions: dict[str, dict[str, Any]] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Send each job, in arrival order, to the fitting machine that frees up first."""
        free_at = dict.fromkeys(machines, 0.0)
        position = {m: i for i, m in enumerate(machines)}
        assignment: dict[str, str] = {}
        self.decisions = {}
        for name in arrival_order(scheduler_job):
            job = scheduler_job[name]
            candidates = fitting_machines(name, job, machines, "Greedy")
            chosen = min(candidates, key=lambda m: (free_at[m], position[m]))
            self.decisions[name] = {"machine": chosen, "free_at": dict(free_at)}
            free_at[chosen] += processing_time(job.job_info, machines[chosen])
            assignment[name] = chosen
        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job


@register_algorithm("Random")
class Random:
    """Uniformly random fitting machine, FIFO, one job at a time per machine."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Send each job, in arrival order, to a fitting machine drawn at random (seeded)."""
        generator = random.Random(self.seed)
        assignment = {
            name: generator.choice(fitting_machines(name, scheduler_job[name], machines, "Random"))
            for name in arrival_order(scheduler_job)
        }
        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job


@register_algorithm("RoundRobin")
class RoundRobin:
    """Machines in cyclic order; a job skips machines it doesn't fit (FidelityGNN's w = 0 rule)."""

    def execute(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]) -> dict[str, SchedulerJobInfo]:
        """Send each job, in arrival order, to the next machine in turn that it fits."""
        names = arrival_order(scheduler_job)
        candidates = {
            name: fitting_machines(name, scheduler_job[name], machines, "RoundRobin") for name in names
        }
        queue_one_at_a_time(scheduler_job, round_robin(names, candidates, list(machines)))
        return scheduler_job


class _DeviceRanking:
    """Every job to the fitting machine with the best device-level score, one at a time."""

    name = ""

    def score(self, machine: MachineCharacteristic) -> float:   # lower is better
        raise NotImplementedError

    def execute(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]) -> dict[str, SchedulerJobInfo]:
        position = {m: i for i, m in enumerate(machines)}
        scores = {m: self.score(machine) for m, machine in machines.items()}
        assignment = {
            name: min(fitting_machines(name, scheduler_job[name], machines, self.name),
                      key=lambda m: (scores[m], position[m]))
            for name in arrival_order(scheduler_job)
        }
        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job


def device_gate_mean(machine: MachineCharacteristic, field: str) -> float:
    """Mean `error` or `duration` over every calibrated gate instance (measurement excluded)."""
    if not is_calibrated(machine):
        return 0.0
    target = machine.quantum_machine.target
    values = [
        getattr(properties, field)
        for name in target.operation_names if name not in NON_GATES
        for qargs, properties in (target[name] or {}).items()
        if qargs is not None and properties is not None and getattr(properties, field)
    ]
    return sum(values) / len(values) if values else 0.0


@register_algorithm("SEF")
class SEF(_DeviceRanking):
    """QFOR's Smallest Error First: "the smallest average error rates of all gate operations"."""

    name = "SEF"

    def score(self, machine: MachineCharacteristic) -> float:
        """Mean calibrated gate error of the machine (lower ranks first)."""
        return device_gate_mean(machine, "error")


@register_algorithm("FDF")
class FDF(_DeviceRanking):
    """QFOR's Fastest Duration First: "the fastest average gate duration times"."""

    name = "FDF"

    def score(self, machine: MachineCharacteristic) -> float:
        """Mean calibrated gate duration of the machine (lower ranks first)."""
        return device_gate_mean(machine, "duration")


@register_algorithm("BestFidelity")
class BestFidelity:
    """Each job to the machine where its compiled circuit has the highest success
    probability (product of 1 - calibrated error, readout included), ignoring load."""

    def __init__(self) -> None:
        self.decisions: dict[str, dict[str, Any]] = {}

    def execute(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]) -> dict[str, SchedulerJobInfo]:
        """Send each job to the fitting machine with its highest estimated fidelity, ignoring load."""
        position = {m: i for i, m in enumerate(machines)}
        assignment: dict[str, str] = {}
        self.decisions = {}
        for name in arrival_order(scheduler_job):
            info = scheduler_job[name].job_info
            fidelity = {
                m: estimated_fidelity(info, machines[m])
                for m in fitting_machines(name, scheduler_job[name], machines, "BestFidelity")
            }
            assignment[name] = max(fidelity, key=lambda m: (fidelity[m], -position[m]))
            self.decisions[name] = {"machine": assignment[name], "fidelity": fidelity}
        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job


@register_algorithm("ParallelRoundRobin")
class ParallelRoundRobin:
    """QuFlex's Parallel Round Robin: "Fills an idle computer with as many jobs as possible,
    respecting a 75% qubit utilization limit."

    Choices: the batch is simulated on the engine's run times; the idle computer is the
    one that frees up first (ties in cyclic order after the last one filled); "as many jobs
    as possible" scans the queue in order and takes every job that still fits the limit
    (floor of 75% of the machine's qubits); a job wider than the limit but fitting the
    machine runs alone when it heads a batch, otherwise it could never run. A batch lasts
    as long as its longest job, and each batch waits for the previous one on its machine.
    """

    def __init__(self, utilization_limit: float = 0.75) -> None:
        if not 0 < utilization_limit <= 1:
            raise ValueError(f"utilization_limit must be in (0, 1], got {utilization_limit}.")
        self.utilization_limit = float(utilization_limit)
        self.batches: list[tuple[str, list[str]]] = []

    def execute(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]) -> dict[str, SchedulerJobInfo]:
        """Fill the next idle machine with queued jobs up to the qubit limit, batch by batch."""
        order = list(machines)
        queue = arrival_order(scheduler_job)
        for name in queue:
            fitting_machines(name, scheduler_job[name], machines, "ParallelRoundRobin")
        free_at = dict.fromkeys(order, 0.0)
        last = -1
        self.batches = []
        while queue:
            usable = [m for m in order if any(fits(scheduler_job[n].job_info, machines[m]) for n in queue)]
            machine = min(usable, key=lambda m: (free_at[m], (order.index(m) - last - 1) % len(order)))
            limit = max(1, math.floor(self.utilization_limit * machines[machine].capacity))
            batch = self._batch(queue, machine, scheduler_job, machines, limit)
            for name in batch:
                queue.remove(name)
            free_at[machine] += max(self._run_seconds(n, scheduler_job[n].job_info, machines[machine]) for n in batch)
            last = order.index(machine)
            self.batches.append((machine, batch))

        self._apply(scheduler_job, order)
        return scheduler_job

    def _run_seconds(self, name: str, info: JobInfo, machine: MachineCharacteristic) -> float:
        return processing_time(info, machine)

    def _batch(
        self, queue: list[str], machine: str, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic], limit: int
    ) -> list[str]:
        """Every queued job (in order) that still fits within `limit` qubits; a job wider
        than the limit runs alone when it heads the batch."""
        batch: list[str] = []
        used = 0
        for name in queue:
            info = scheduler_job[name].job_info
            if not fits(info, machines[machine]):
                continue
            width = info.width
            if not batch and width > limit:
                return [name]
            if used + width <= limit:
                batch.append(name)
                used += width
        return batch

    def _apply(self, scheduler_job: dict[str, SchedulerJobInfo], order: list[str]) -> None:
        """Each batch waits for the previous batch on its machine; its jobs run together."""
        previous: dict[str, list[JobInfo]] = {m: [] for m in order}
        dispatch = dict.fromkeys(order, 0)
        for machine, batch in self.batches:
            for name in batch:
                job = scheduler_job[name]
                job.assigned_machine = machine
                job.dispatch_order = dispatch[machine]
                job.depends_on = merge_dependencies(job.depends_on or [], previous[machine])
                dispatch[machine] += 1
            previous[machine] = [scheduler_job[n].job_info for n in batch]


@register_algorithm("QuCloudPlus")
class QuCloudPlus(ParallelRoundRobin):
    """The QuCloud+ scheduler (Liu & Dou, ACM TACO 2024, Alg. 5; Alg. 6 of arXiv:2207.14483v1)
    as QGroup and QuFlex use it as a baseline: "modified ... to use the qubit bound from
    Parallel RR instead of the job count bound", assigning workloads to computers in turn.
    Algorithm numbers below are the TACO article's, equation numbers the arXiv version's.

    Alg. 5 on the next idle machine: the first queued job P0 that fits it, then candidates
    among the next `window` jobs that can join it, sorted by fitness with P0 (Eq. 4)
        fitness = 1 / (P.n_qubits x S(|P.depth - P0.depth|)),  S = logistic sigmoid,
    each added if every job of the workload keeps its EPST violation
        1 - co-located EPST / separate EPST  <=  epsilon.
    EPST is the product of (1 - calibrated error) over the job compiled for the machine,
    alone (separate) or with the workload (co-located). The paper's own EPST (Eq. 5 of
    arXiv:2207.14483v1) raises the average reliability (1 - error) of the job's physical
    qubits to its gate and qubit counts instead; neither has a crosstalk term.
    epsilon = 0.15, the value with the paper's best throughput. The job-count bound M is
    replaced by the qubit bound (75% of the machine, QGroup's modification). Depth is the
    circuit's before compilation; `window` 50 is the queue window QGroup's simulation gives
    every scheduler.

    Qubits: every workload, a job alone included, gets the layout of QuCloud+'s community
    partition and qubit allocation (Alg. 1-3, `qucloud_mapping.py`), and both EPSTs are those
    of the jobs compiled with it; a candidate that finds no community is refused. Its router,
    X-SWAP, is not reproduced: every batch is routed by the engine's compiler.
    `qubit_placement=False` leaves the layout to the compiler too, to measure what choosing it
    is worth.
    """

    def __init__(
        self, epsilon: float = 0.15, utilization_limit: float = 0.75, window: int = 50, qubit_placement: bool = True
    ) -> None:
        super().__init__(utilization_limit=utilization_limit)
        if not 0 <= epsilon <= 1:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}.")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}.")
        self.epsilon = float(epsilon)
        self.window = int(window)
        self.qubit_placement = bool(qubit_placement)
        self._separate: dict[tuple[str, str], float] = {}

    def execute(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]) -> dict[str, SchedulerJobInfo]:
        """ParallelRoundRobin with QuCloud+'s fitness and EPST-loss rules for building each batch."""
        self._separate = {}
        self._devices = Device.of(machines) if self.qubit_placement else {}
        self._trees = {name: hierarchy_tree(device) for name, device in self._devices.items()}
        self._layouts: dict[str, tuple[int, ...]] = {}   # of the jobs already in a batch
        schedule = super().execute(scheduler_job, machines)
        for name, layout in self._layouts.items():
            schedule[name].initial_layout = layout
        return schedule

    def _run_seconds(self, name: str, info: JobInfo, machine: MachineCharacteristic) -> float:
        if name not in self._layouts:
            return processing_time(info, machine)
        return processing_time(info, machine, compiled=compile_alone(info, machine, self._layouts[name]))

    def _map(self, names: list[str], machine: str, scheduler_job: dict[str, SchedulerJobInfo]) -> dict[str, tuple[int, ...]] | None:
        """QuCloud+'s layout of a workload; None if it finds no place for all of it."""
        circuits = {n: representative_circuit(scheduler_job[n].job_info) for n in names}
        return map_workload(circuits, self._devices[machine], self._trees[machine])

    def _batch(
        self, queue: list[str], machine: str, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic], limit: int
    ) -> list[str]:
        batch = self._workload(queue, machine, scheduler_job, machines, limit)
        if batch and machine in self._devices:
            self._layouts.update(self._map(batch, machine, scheduler_job) or {})
        return batch

    def _workload(
        self, queue: list[str], machine: str, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic], limit: int
    ) -> list[str]:
        """Alg. 5's loop body: the first queued job and the candidates that may join it."""
        fitting = [n for n in queue if fits(scheduler_job[n].job_info, machines[machine])]
        if not fitting:
            return []
        first = fitting[0]
        width = {n: scheduler_job[n].job_info.width for n in fitting}
        if width[first] > limit:
            return [first]
        depth = {n: representative_circuit(scheduler_job[n].job_info).depth() for n in fitting}

        def fitness(name: str) -> float:
            return 1.0 / (width[name] * (1.0 / (1.0 + math.exp(-abs(depth[name] - depth[first])))))

        candidates = [n for n in fitting[1:1 + self.window] if width[first] + width[n] <= limit]
        candidates.sort(key=fitness, reverse=True)      # stable: ties keep queue order
        workload, used = [first], width[first]
        for candidate in candidates:
            if used + width[candidate] > limit:
                continue
            trial = workload + [candidate]
            if self._within_epsilon(trial, machine, scheduler_job, machines):
                workload, used = trial, used + width[candidate]
        return workload

    def _within_epsilon(self, names: list[str], machine: str, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]) -> bool:
        target = machines[machine]
        if not is_calibrated(target):
            return True
        infos = {n: scheduler_job[n].job_info for n in names}
        # cut subcircuits are compiled as their first subexperiment, like QGroup's EPST
        runnable = {n: representative_job(info) for n, info in infos.items()}
        together = None
        if machine in self._devices:
            layouts = self._map(names, machine, scheduler_job)
            if layouts is None:
                return False
            together = [q for n in names for q in layouts[n]]
        co_located = per_job_success_probability(target, runnable, together)
        for name in names:
            separate = self._alone(name, machine, scheduler_job, target)
            if separate > 0 and 1 - co_located[name] / separate > self.epsilon:
                return False
        return True

    def _alone(self, name: str, machine: str, scheduler_job: dict[str, SchedulerJobInfo], target: MachineCharacteristic) -> float:
        """Separate EPST: the job's estimated fidelity with the machine to itself."""
        key = (name, machine)
        if key not in self._separate:
            info = scheduler_job[name].job_info
            layout = (self._map([name], machine, scheduler_job) or {}) if machine in self._devices else {}
            self._separate[key] = (
                placed(info, self._devices[machine], layout[name]).fidelity if layout else estimated_fidelity(info, target)
            )
        return self._separate[key]
