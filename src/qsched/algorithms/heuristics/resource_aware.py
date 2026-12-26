"""ResourceAware: per-circuit choice between intact, cut-on-one-QPU and cut-across-QPUs.

After Howe, Mundada, O'Shaughnessy, Abdullahi & Anwar, "Resource-Aware Scheduling for
Distributed Quantum Computing" (arXiv:2610.30482). Jobs are taken in FIFO order; for
each, ChoosePlan (Alg. 3) builds the feasible plans and keeps the one with the lowest
score:
    Plan A(q)       the circuit intact on QPU q;
    Plan B(q)       cut, every subcircuit run one after another on QPU q;
    Plan C(Q', s)   cut, subcircuits spread over a subset Q' of the top-k QPUs by the
                    makespan-greedy assignment s (Alg. 1).

    score(p) = w_T (W + X) + w_F F_p + w_C C_p + w_Q (1 - F_hat_p)          (2)
    F_p      = delta_F max(0, n_l - 2) + delta_w k                          (3)
    C_p      = delta_C max(0, |Q_p| - 1)                                    (4)
    F_hat    = exp(-eps_2q n_2q - eps_1q n_1q)                              (5)
    Alg. 1:  labels by decreasing max_q c(l, q);
             q* = argmin over q with kappa'_q > 0 of lambda_q + c(l, q) - w_qual F_hat_q

W is the queue wait before the plan's QPU work starts and X the per-shot blocking time
from the transpiled schedule (Eq. 9), not multiplied by the shots, as the paper states.
Because X is per shot, the score does not see the QPD subexperiments a cut adds; the
penalties F_p and C_p are what stand against cutting. Batch mode, as in the paper's
batch experiments: every job is submitted at t = 0.

The paper gives no code and none of its constants (weights, penalties, w_qual, top-k).
Choices made here, all constructor parameters:
- Weights w_T = w_F = w_C = w_Q = 1; delta_F = 0.1, delta_w = 0.1 per cut, delta_C =
  0.05 s per extra QPU (inside the paper's 0-0.50 s/QPU sweep); w_qual = 0.01; top-k = 3
  (the paper's default pool has 3 QPUs, so every subset of size >= 2 is tried).
- Multi-QPU aggregation, which the paper leaves open: W + X of plans B and C is
  max over used QPUs of (start of its first subcircuit + sum of its subcircuits' X),
  the structure of the paper's Plan-C makespan (Eq. 6). F_hat of a cut plan is the
  product of its subcircuits' F_hat on their QPUs.
- eps_1q, eps_2q are the device's mean calibrated gate errors (`estimators.
  mean_gate_errors`); n_1q, n_2q are counted on the circuit compiled for that device
  (a subcircuit's first QPD subexperiment).
- Cutting: every eligible job is cut into 2 subcircuits of equal size (the paper's
  partitioner "consistently returns 2-label minimum cuts"), with this repository's
  gate cutter (SchedulingCutterHelper, whose cost replaces the paper's 4^{k_w} wire
  cuts); k in Eq. (3) is the number of cut gates. A cut over the subexperiment budget
  makes plans B and C infeasible. Jobs PreSchedulePhase already cut (they fit no QPU
  whole) keep their subcircuits and can take plan B or C only.
- In Alg. 1, c(l, q) is subcircuit l's full run time on q (`estimators.
  processing_time`), kappa_q = ceil(n_l / |Q'|) subcircuits, and only QPUs a subcircuit
  fits are candidates.
- SLO filtering and the WAIT plan are not used: the benchmark sets no SLOs, and in batch
  mode some plan is always feasible. Communication and reconstruction times (Eqs. 7-8)
  only enter the paper's SLO makespan, so they are not needed.
- Reservations: the paper reserves "disjoint connected qubit subsets" at arbitrary times; the
  engine runs one composite batch per QPU at a time. Each QPU is therefore a sequence of
  batch slots. A job joins an existing slot if the slot's free qubits have a connected set of
  its width and it does not lengthen the slot (the last slot may grow), else it opens a new
  slot after the last one; it takes the earliest such start. Slots become batches: dispatch
  order = slot index, each slot waits for the previous.
- Which connected set: the paper doesn't say. The job gets the free one where, compiled into
  it, its estimated fidelity is highest (`placement.region_placements`), and the engine
  compiles the batch with that layout. X, F_hat and the run time are those of the job compiled
  there. `region_choice="room"` takes the free region that leaves the largest connected set of
  free qubits instead (ties: the highest fidelity), to measure what this choice decides: more
  jobs share a QPU, on noisier qubits. `qubit_placement=False` drops the connectivity rule and leaves the layout to the
  compiler, to measure what choosing the qubits is worth.

Notation in the code (`_score`, `_estimate`, `_assign`):
    plan p, score(p)       `_Plan` (`kind` "A", "B" or "C"), `_Plan.score`
    W + X                  `time_term`: max over used QPUs of `first_start[q] + per_shot[q]`
    X, F_hat               the first and second values of `_estimate(info, q, placement)`;
                           a plan's F_hat: `quality`
    F_p, n_l, k            `fragmentation`, `labels`, `cuts`;  C_p: `coordination`
    w_T, w_F, w_C, w_Q     same names, as are `delta_F`, `delta_w`, `delta_C`, `w_qual`, `top_k`
    eps_1q, eps_2q         `self._errors[qpu]`;  n_1q, n_2q: `gate_counts(compiled)`
    Alg. 1                 c(l, q): `cost[(n, q)]` (full run seconds);  lambda_q: `load[q]`;
                           kappa'_q: `room[q]`
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

from qsched.algorithms.common import queue_batches
from qsched.algorithms.estimators import (
    UNCALIBRATED_LAYER_TIME,
    compile_alone,
    fits,
    gate_counts,
    is_calibrated,
    mean_gate_errors,
    processing_time,
    representative_circuit,
)
from qsched.algorithms.placement import Device, Placement, region_placements
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

# Fields cutting writes on the parent job (cutter_pipeline.py)
_CUT_FIELDS = ("cutting_overhead", "cutting_context", "children_jobs")

# The subcircuits of a job, its cut count, and the subcircuits if they were cut here
_Partition = tuple[dict[str, SchedulerJobInfo] | None, int, dict[str, SchedulerJobInfo] | None]


@dataclass
class _Slot:
    start: float
    end: float
    used: int
    members: list[str] = field(default_factory=list)
    qubits: frozenset[int] = frozenset()     # physical qubits the members reserve, if placed


@dataclass
class _Plan:
    kind: str                                # "A", "B" or "C"
    placement: list[tuple[str, str]]         # (job or subcircuit name, QPU) in placement order
    score: float
    children: dict[str, SchedulerJobInfo] | None = None  # subcircuits from cutting a root job


# A place a job can take on a QPU and its run seconds there
_Option = tuple[Placement, float]


class _Timeline:
    """Batch slots per QPU, in execution order, and the qubits each job got in its slot.

    With `keep_room`, the QPUs' devices, a job takes the region that leaves the most room.
    """

    def __init__(self, machines: dict[str, MachineCharacteristic], keep_room: dict[str, Device] | None = None) -> None:
        self.keep_room = keep_room or {}
        self.capacity = {name: m.capacity for name, m in machines.items()}
        self.slots: dict[str, list[_Slot]] = {name: [] for name in machines}
        self.placements: dict[tuple[str, str], Placement] = {}   # (job, QPU)

    def copy(self) -> _Timeline:
        other = _Timeline.__new__(_Timeline)
        other.capacity = self.capacity
        other.keep_room = self.keep_room
        other.slots = {
            q: [_Slot(s.start, s.end, s.used, list(s.members), s.qubits) for s in slots] for q, slots in self.slots.items()
        }
        other.placements = dict(self.placements)
        return other

    def available_at(self, qpu: str) -> float:
        return self.slots[qpu][-1].end if self.slots[qpu] else 0.0

    def place(
        self, qpu: str, name: str, width: int, duration: float, ready: float = 0.0, options: list[_Option] | None = None
    ) -> float:
        """Put a job in the earliest slot that takes it; returns its start time.

        `options` are the job's connected regions on the QPU, best first, with their own durations
        (`_pick` chooses among those whose qubits are free); None counts qubits only.
        """
        slots = self.slots[qpu]
        for index, slot in enumerate(slots):
            last = index == len(slots) - 1
            if slot.start < ready or slot.used + width > self.capacity[qpu]:
                continue
            option = self._pick(qpu, options, slot.qubits)
            if options is not None and option is None:
                continue
            seconds = option[1] if option else duration
            if slot.start + seconds <= slot.end or last:
                self._join(slot, qpu, name, width, seconds, option)
                return slot.start
        start = max(self.available_at(qpu), ready)
        slots.append(_Slot(start, start, 0))
        option = self._pick(qpu, options, frozenset())
        self._join(slots[-1], qpu, name, width, option[1] if option else duration, option)
        return start

    def _pick(self, qpu: str, options: list[_Option] | None, taken: frozenset[int]) -> _Option | None:
        """The best region outside `taken`, or the one that leaves the most room (first on ties)."""
        free = [o for o in options or () if not o[0].qubits & taken]
        if not free or qpu not in self.keep_room:
            return free[0] if free else None
        device = self.keep_room[qpu]
        return max(free, key=lambda o: device.largest_region_without(taken | o[0].qubits))

    def _join(self, slot: _Slot, qpu: str, name: str, width: int, seconds: float, option: _Option | None) -> None:
        slot.used += width
        slot.members.append(name)
        slot.end = max(slot.end, slot.start + seconds)
        if option is not None:
            slot.qubits |= option[0].qubits
            self.placements[name, qpu] = option[0]


@register_algorithm("ResourceAware")
class ResourceAware:
    """Intact / cut-single / cut-multi plan choice per job (Howe et al., arXiv:2610.30482)."""

    def __init__(
        self,
        w_T: float = 1.0,
        w_F: float = 1.0,
        w_C: float = 1.0,
        w_Q: float = 1.0,
        delta_F: float = 0.1,
        delta_w: float = 0.1,
        delta_C: float = 0.05,
        w_qual: float = 0.01,
        top_k: int = 3,
        allow_cutting: bool = True,
        qubit_placement: bool = True,
        region_choice: str = "fidelity",
    ) -> None:
        self.w_T, self.w_F, self.w_C, self.w_Q = float(w_T), float(w_F), float(w_C), float(w_Q)
        self.delta_F, self.delta_w, self.delta_C = float(delta_F), float(delta_w), float(delta_C)
        self.w_qual = float(w_qual)
        self.top_k = int(top_k)
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        self.allow_cutting = bool(allow_cutting)
        self.qubit_placement = bool(qubit_placement)
        if region_choice not in ("fidelity", "room"):
            raise ValueError(f"region_choice must be 'fidelity' or 'room', got {region_choice!r}.")
        self.region_choice = region_choice
        self.plans: dict[str, str] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Choose plan A, B or C for each job in FIFO order and reserve its batch slots."""
        self._machines = machines
        self._devices = Device.of(machines) if self.qubit_placement else {}
        # By job name: the subcircuits of a cut that isn't kept are freed, and their id() can come back
        self._regions: dict[tuple[str, str], list[Placement]] = {}
        self._estimate_cache: dict[tuple[str, str, tuple[int, ...] | None], tuple[float, float, float]] = {}
        self._uncut_state: dict[str, dict[str, Any]] = {}
        self._errors = {
            name: mean_gate_errors(m.quantum_machine.target) if is_calibrated(m) else (0.0, 0.0)
            for name, m in machines.items()
        }

        timeline = _Timeline(machines, self._devices if self.region_choice == "room" else None)
        scheduled: dict[str, SchedulerJobInfo] = {}
        self.plans = {}
        for unit, members in self._units(scheduler_job):
            plan = self._choose_plan(unit, members, timeline)
            if plan.children is None and unit in self._uncut_state:
                self._restore(members[unit].job_info, self._uncut_state[unit])
            jobs = plan.children if plan.children is not None else members
            self._place(plan.kind, plan.placement, jobs, timeline)
            scheduled.update({name: jobs[name] for name, _ in plan.placement})
            self.plans[unit] = plan.kind

        self._apply(scheduled, timeline)
        return scheduled

    # ------------------------------------------------------------------
    # Jobs and estimates
    # ------------------------------------------------------------------

    @staticmethod
    def _units(scheduler_job: dict[str, SchedulerJobInfo]) -> list[tuple[str, dict[str, SchedulerJobInfo]]]:
        """Jobs in FIFO order; subcircuits of one cut parent form one unit."""
        units: dict[str, dict[str, SchedulerJobInfo]] = {}
        arrival: dict[str, tuple[float, int]] = {}
        for index, (name, job) in enumerate(scheduler_job.items()):
            parent = job.job_info.parent_job
            key = (parent.job_name or name) if parent is not None else name
            units.setdefault(key, {})[name] = job
            arrival.setdefault(key, (job.job_info.arrival_time or 0.0, index))
        return sorted(units.items(), key=lambda item: arrival[item[0]])

    @staticmethod
    def _width(info: JobInfo) -> int:
        return representative_circuit(info).num_qubits

    def _places(self, info: JobInfo, qpu: str) -> list[Placement]:
        """The connected regions a job can take on a QPU, best first (empty: the compiler places it)."""
        if qpu not in self._devices:
            return []
        key = (info.require_name(), qpu)
        if key not in self._regions:
            self._regions[key] = region_placements(info, self._devices[qpu])
        return self._regions[key]

    def _estimate(self, info: JobInfo, qpu: str, placement: Placement | None = None) -> tuple[float, float, float]:
        """(X per-shot seconds, F_hat, full run seconds) of a job on a QPU, in its best region by default."""
        if placement is None:
            placement = next(iter(self._places(info, qpu)), None)
        key = (info.require_name(), qpu, placement.layout if placement else None)
        if key not in self._estimate_cache:
            machine = self._machines[qpu]
            compiled = None
            if is_calibrated(machine):
                compiled = placement.compiled if placement else compile_alone(info, machine)
                per_shot = float(compiled.estimate_duration(machine.quantum_machine.target, unit="s"))
                n_1q, n_2q = gate_counts(compiled)
                eps_1q, eps_2q = self._errors[qpu]
                quality = math.exp(-eps_2q * n_2q - eps_1q * n_1q)
            else:
                per_shot = max(representative_circuit(info).depth(), 1) * UNCALIBRATED_LAYER_TIME
                quality = 1.0
            self._estimate_cache[key] = (per_shot, quality, processing_time(info, machine, compiled=compiled))
        return self._estimate_cache[key]

    # ------------------------------------------------------------------
    # ChoosePlan (Alg. 3)
    # ------------------------------------------------------------------

    def _choose_plan(self, unit: str, members: dict[str, SchedulerJobInfo], timeline: _Timeline) -> _Plan:
        """Alg. 3: every feasible plan A, then B, then C; the lowest score wins (first on ties)."""
        whole = unit in members and members[unit].job_info.parent_job is None
        candidates = self._plans_a(unit, members, timeline) if whole else []

        pieces, cuts, children = self._partition(unit, members, whole)
        if pieces is not None:
            candidates += self._plans_b(pieces, timeline, cuts, children)
            candidates += self._plans_c(pieces, timeline, cuts, children)

        if not candidates:
            raise ValueError(f"ResourceAware: no feasible plan for job '{unit}'.")
        return min(candidates, key=lambda plan: plan.score)

    def _plans_a(self, unit: str, members: dict[str, SchedulerJobInfo], timeline: _Timeline) -> list[_Plan]:
        """Plan A on every QPU the uncut job fits."""
        info = members[unit].job_info
        return [
            self._score("A", [(unit, q)], members, timeline, cuts=0, children=None)
            for q in self._machines if fits(info, self._machines[q])
        ]

    def _plans_b(
        self, pieces: dict[str, SchedulerJobInfo], timeline: _Timeline, cuts: int, children: dict[str, SchedulerJobInfo] | None
    ) -> list[_Plan]:
        """Plan B on every QPU all the pieces fit, run one after another."""
        plans: list[_Plan] = []
        for q in self._machines:
            if all(fits(pieces[n].job_info, self._machines[q]) for n in pieces):
                placement = [(n, q) for n in pieces]
                plans.append(self._score("B", placement, pieces, timeline, cuts, children))
        return plans

    def _plans_c(
        self, pieces: dict[str, SchedulerJobInfo], timeline: _Timeline, cuts: int, children: dict[str, SchedulerJobInfo] | None
    ) -> list[_Plan]:
        """Plan C on every subset (2 or more) of the top-k QPUs by availability (Alg. 1 placement)."""
        plans: list[_Plan] = []
        ranked = sorted(self._machines, key=timeline.available_at)[: self.top_k]
        for size in range(2, len(ranked) + 1):
            for subset in itertools.combinations(ranked, size):
                placement = self._assign(pieces, list(subset))
                if placement is not None:
                    plans.append(self._score("C", placement, pieces, timeline, cuts, children))
        return plans

    def _partition(self, unit: str, members: dict[str, SchedulerJobInfo], whole: bool) -> _Partition:
        """Subcircuits of the job, its cut count, and the new subcircuits if it was cut here."""
        if not whole:  # already cut by PreSchedulePhase
            info = next(iter(members.values())).job_info
            parent = info.parent_job
            context = parent.cutting_context if parent is not None else None
            if context is not None and context.num_cuts:
                return members, context.num_cuts, None   # exact, also for wire cuts (overhead 16)
            overhead = parent.cutting_overhead if parent is not None else 0.0
            return members, self._cuts_from_overhead(overhead), None
        if not self.allow_cutting or not SchedulingCutterHelper.can_cut(members[unit]):
            return None, 0, None
        plan = SchedulingCutterHelper.estimate_cut(members[unit])
        if plan is None or plan.num_cuts == 0 or not SchedulingCutterHelper.within_budget(plan):
            return None, 0, None
        info = members[unit].job_info
        self._uncut_state[unit] = {field: getattr(info, field) for field in _CUT_FIELDS}
        children = SchedulingCutterHelper.cut_job(members[unit])
        return children, plan.num_cuts, children

    @staticmethod
    def _restore(info: JobInfo, state: dict[str, Any]) -> None:
        """Undo what cutting wrote on a job that runs intact after all (plan A)."""
        for name, value in state.items():
            setattr(info, name, value)

    @staticmethod
    def _cuts_from_overhead(overhead: float) -> int:
        """Cut-gate count from the QPD sampling overhead (9 per cut CNOT)."""
        return round(math.log(overhead, 9)) if overhead and overhead > 1 else 0

    def _assign(self, pieces: dict[str, SchedulerJobInfo], subset: list[str]) -> list[tuple[str, str]] | None:
        """Alg. 1: makespan-greedy subcircuit-to-QPU assignment with quality tie-breaking."""
        names = list(pieces)
        cost = {
            (n, q): self._estimate(pieces[n].job_info, q)[2]
            for n in names for q in subset if fits(pieces[n].job_info, self._machines[q])
        }
        if any(not any((n, q) in cost for q in subset) for n in names):
            return None
        load = dict.fromkeys(subset, 0.0)
        room = {q: math.ceil(len(names) / len(subset)) for q in subset}
        order = sorted(names, key=lambda n: -max(cost[(n, q)] for q in subset if (n, q) in cost))
        placement: list[tuple[str, str]] = []
        for n in order:
            options = [q for q in subset if room[q] > 0 and (n, q) in cost]
            if not options:
                return None
            best = min(
                options,
                key=lambda q: load[q] + cost[(n, q)] - self.w_qual * self._estimate(pieces[n].job_info, q)[1],
            )
            placement.append((n, best))
            load[best] += cost[(n, best)]
            room[best] -= 1
        return placement

    def _score(
        self,
        kind: str,
        placement: list[tuple[str, str]],
        jobs: dict[str, SchedulerJobInfo],
        timeline: _Timeline,
        cuts: int,
        children: dict[str, SchedulerJobInfo] | None,
    ) -> _Plan:
        """Eq. (2) on a trial placement of the plan."""
        trial = timeline.copy()
        first_start = self._place(kind, placement, jobs, trial)
        per_shot: dict[str, float] = {}
        quality = 1.0
        for name, q in placement:
            x, f_hat, _ = self._estimate(jobs[name].job_info, q, trial.placements.get((name, q)))
            per_shot[q] = per_shot.get(q, 0.0) + x
            quality *= f_hat
        time_term = max(first_start[q] + per_shot[q] for q in first_start)
        labels = len(placement) if kind != "A" else 1
        fragmentation = 0.0 if kind == "A" else self.delta_F * max(0, labels - 2) + self.delta_w * cuts
        coordination = self.delta_C * max(0, len(first_start) - 1) if kind == "C" else 0.0
        score = (
            self.w_T * time_term + self.w_F * fragmentation + self.w_C * coordination + self.w_Q * (1.0 - quality)
        )
        return _Plan(kind=kind, placement=placement, score=score, children=children)

    def _place(
        self, kind: str, placement: list[tuple[str, str]], jobs: dict[str, SchedulerJobInfo], timeline: _Timeline
    ) -> dict[str, float]:
        """Reserve the plan's work on the timeline; start of the first piece on each QPU.

        Plan B runs its subcircuits one after another, so each waits for the QPU's last slot.
        """
        first_start: dict[str, float] = {}
        for name, q in placement:
            info = jobs[name].job_info
            ready = timeline.available_at(q) if kind == "B" and q in first_start else 0.0
            options = [(p, self._estimate(info, q, p)[2]) for p in self._places(info, q)] or None
            start = timeline.place(q, name, self._width(info), self._estimate(info, q)[2], ready, options)
            first_start.setdefault(q, start)
        return first_start

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

    @staticmethod
    def _apply(scheduled: dict[str, SchedulerJobInfo], timeline: _Timeline) -> None:
        """Each slot becomes one batch: dispatch order = slot index, behind the previous slot."""
        for qpu, slots in timeline.slots.items():
            queue_batches(scheduled, qpu, (slot.members for slot in slots))
        for (name, _), chosen in timeline.placements.items():
            scheduled[name].initial_layout = chosen.layout
