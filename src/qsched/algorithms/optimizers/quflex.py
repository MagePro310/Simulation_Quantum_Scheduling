"""QuFlex: QGroup-style parallel scheduling with adaptive, workload-aware circuit cutting.

After Kulkarni, Orenstein, Li, Xu, Blankenberg & Chaudhary, "QuFlex: Parallel Quantum
Job Scheduling using Adaptive Circuit Cutting" (Supercomputing India 2025,
DOI 10.1109/SCI68648.2025.11333863). No code is published; QuFlex extends QGroup
(same group), so it reuses `qgroup.py`'s MILP (ParallelScheduler), runtime and EPST
estimates and its execution of the BILP matrix.

Algorithm 1 (the main loop):
    repeat
        S <- GenerateSchedule(J, M)
        for each job j of S (machine by machine, group by group):
            sub <- TryCut(j); if sub is null: continue
            N_slots <- sum over machines m, groups g on m of
                       floor((Q_m - sum_{j in g} q_j) / Q_max_sub)             (7)
            if |sub| <= N_slots: J <- J \\ {j} U sub; next round             (8)
        no job cut: return S
Algorithm 2, GenerateSchedule: G <- Partition(J), a DP over the jobs sorted by
runtime (QGroup's Algorithm 1) with the group cost of Eq. (6)
    d(g) = inf if sum q_j > Q, else max T_j / min T_j - 1;
then while G is not empty, the pair (g, m) of lowest T_finish(m, S) + makespan of g
scheduled on m by QGroup's MILP is placed, and g leaves G.

Choices where the paper leaves a value open, or where this framework differs:
- Eq. (6)'s Q is the largest machine's (the paper's eleven IBM devices all have 127+
  qubits, so a group sized for one fits any). A group goes only to a machine every job
  of it fits; on a smaller machine QGroup's MILP shares it out over time. A group
  that overfills a machine leaves it no free slot in Eq. (7) (clamped at 0).
- Partition keeps QGroup's cost alpha = 0.25 per singleton group: with Eq. (6) alone
  a singleton costs 0 and only jobs of equal runtime would ever be grouped. T_j is the
  job's QGroup per-shot runtime averaged over the machines it fits (Partition is
  machine-independent in Algorithm 2).
- Score: T_finish + makespan - fidelity_weight x ln(min EPST of the group), QGroup's
  fidelity term. The text assigns groups "based on the makespan and fidelity
  estimation"; Algorithm 2's listing has no fidelity term (fidelity_weight = 0).
- TryCut (FindCuts + PartitionProblem in the paper, qiskit-addon-cutting's find_cuts
  with an unstated qubits-per-subcircuit): the two-subcircuit cut [a, n - a],
  a >= n/2, with the fewest subexperiments within `scheduling.max_subexperiments`
  (ties to the balanced one), the "minimal sampling overhead" cut. Only root jobs
  are tried, so a subcircuit is never re-cut and the loop ends.
- A cut that passes Eq. (8) is kept only if the schedule regenerated with its
  subcircuits has a shorter makespan, else the next job is tried
  (`require_improvement`). Algorithm 1 checks Eq. (8) alone, but the paper cuts to
  "generate a new schedule which improves qubit utilization and overall makespan"
  and keeps cutting "conservative"; Eq. (8) alone cuts even a 2-qubit job into
  [1, 1] for a 9x longer run whenever a slot is idle. False gives the listing.
- That makespan is the engine's time (`engine_makespan`): each workload of a group
  is one batch lasting its longest member's `estimators.processing_time` (shots x
  (transpiled duration + rep_delay) x subexperiments) for the shots it runs there,
  batches back to back on a machine. Grouping and machine choice keep QGroup's model,
  whose per-workload overhead d = 1.8 s outweighs per-shot gate times (no rep_delay)
  and so cannot see what the subexperiments of a cut cost: under it QuFlex accepted
  cuts that ran 9x longer.
- A cut subcircuit runs the parent's shots for each of its subexperiments, as every
  algorithm here (the engine's reconstruction), not the paper's share of the shots by
  qubit count; its subexperiments stay inside one job (the paper's Fig. 5 draws each
  as a job).
- A group MILP that hits QGroup's time limit falls back to QGroup's greedy
  FastSchedule (QGroup's paper left those runs empty).
- eta = 1.0 and the workload overhead d, as in this repository's QGroup.

Notation in the code:
    J, M         `current` (jobs, cut parents replaced by their subcircuits), `qmachines`
    S            `plan` (a `QGroupPlan`, from `generate_schedule`)
    TryCut(j)    `try_cut` -> sizes [a, n - a] (`_cheapest_cut`); `sub`: the `children` of `_cut`
    N_slots      `free_slots(plan, qmachines, max(sizes))`; Q_max_sub = `max(sizes)`
    G, d(g)      `groups` from `eq6_partition`, whose DP holds the Eq. (6) cost
    T_j          `runtimes[j]`: QGroup's per-shot runtime, averaged over the machines j fits
    T_finish(m)  `finish[machine.id]`; makespan of g on m: `sched.duration` (`_group_schedule`)
"""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, floor, isfinite, log

import numpy as np

from qsched.algorithms.estimators import processing_time
from qsched.algorithms.optimizers.qgroup import (
    QGroup,
    QGroupAssignment,
    QGroupJob,
    QGroupMachine,
    QGroupPlan,
    QGroupSchedule,
    _workload_segments,
    fast_schedule,
    schedule,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting import SchedulingCutterHelper

# What cutting writes on the parent job, undone when QuFlex rejects a tried cut
_CUT_FIELDS = ("cutting_overhead", "cutting_context", "children_jobs")


def eq6_partition(
    jobs: Sequence[QGroupJob], runtimes: Sequence[float], capacity: int, alpha: float = 0.25,
) -> list[tuple[QGroupJob, ...]]:
    """QGroup's interval DP over the jobs sorted by runtime, with the group cost of Eq. (6).

    A singleton costs alpha (QGroup's), a larger group d(g): infinite if its qubits exceed
    `capacity`, else max T / min T - 1. Ties keep the larger group.
    """
    n = len(jobs)
    if not n:
        return []
    order = sorted(range(n), key=lambda i: (runtimes[i], i))
    ordered = [jobs[i] for i in order]
    times = [runtimes[i] for i in order]
    qubits = np.cumsum([0] + [j.qubits for j in ordered])

    dp = np.full((n, n + 1), np.inf)
    split = np.zeros((n, n + 1), dtype=int)
    dp[:, 1] = alpha
    for length in range(2, n + 1):
        for start in range(n - length + 1):
            end = start + length
            if qubits[end] - qubits[start] <= capacity:
                dp[start, length] = times[end - 1] / times[start] - 1.0
            for k in range(1, length):
                candidate = dp[start, k] + dp[start + k, length - k]
                if candidate < dp[start, length]:
                    dp[start, length], split[start, length] = candidate, k

    groups, stack = [], [(0, n)]
    while stack:
        start, length = stack.pop()
        k = int(split[start, length])
        if k == 0:
            groups.append(tuple(ordered[start:start + length]))
        else:
            stack.extend([(start + k, length - k), (start, k)])
    return groups


@register_algorithm("QuFlex")
class QuFlex(QGroup):
    """QuFlex (Kulkarni et al., SCI 2025): QGroup grouping plus adaptive cutting into idle slots."""

    def __init__(
        self,
        alpha: float = 0.25,
        delta: int = 1,
        eta: float = 1.0,
        runtime_scale: float = 0.748,
        overhead: float = 1.8,
        fidelity_weight: float = 1.0,
        time_limit: float | None = 30.0,
        require_improvement: bool = True,
        max_iterations: int | None = None,
    ):
        super().__init__(alpha=alpha, delta=delta, eta=eta, runtime_scale=runtime_scale, overhead=overhead,
                         fidelity_weight=fidelity_weight, time_limit=time_limit)
        if max_iterations is not None and max_iterations < 0:
            raise ValueError(f"max_iterations must be >= 0 or None, got {max_iterations}.")
        self.require_improvement = bool(require_improvement)
        self.max_iterations = max_iterations
        self.cuts: dict[str, list[int]] = {}
        self.iterations = 0
        self.plan: QGroupPlan | None = None
        self.makespan_estimate = 0.0

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Algorithm 1: schedule, cut the first job that fits idle slots, repeat while it helps."""
        if not scheduler_job:
            return scheduler_job
        current = dict(scheduler_job)
        self.bind(current, machines)
        self._schedule_cache: dict[tuple, QGroupSchedule] = {}
        self._cut_cache: dict[str, list[int] | None] = {}
        self._generated: dict[str, tuple[dict, dict, dict]] = {}
        self.cuts, self.iterations = {}, 0
        qmachines = self._convert_machines(machines)

        self._processing_cache: dict[tuple[str, str], float] = {}
        plan = self.generate_schedule(current, qmachines)
        span = self.engine_makespan(plan, current)
        while self.max_iterations is None or self.iterations < self.max_iterations:
            self.iterations += 1
            accepted = None
            for name in [j.id for rows in plan.assignments.values() for a in rows for j in a.schedule.jobs]:
                sizes = self.try_cut(current[name])
                if sizes is None or len(sizes) > self.free_slots(plan, qmachines, max(sizes)):
                    continue
                children = self._cut(current[name], sizes)
                candidate = _replace(current, name, children)
                self._jobs = candidate
                new_plan = self.generate_schedule(candidate, qmachines)
                new_span = self.engine_makespan(new_plan, candidate)
                if not self.require_improvement or new_span < span:
                    accepted = (name, sizes, candidate, new_plan, new_span)
                    break
                self._set_cut_fields(name, "before")
                self._jobs = current
            if accepted is None:
                break
            name, sizes, current, plan, span = accepted
            self._set_cut_fields(name, "after")
            self.cuts[name] = sizes

        self.plan, self.makespan_estimate = plan, span
        return self._apply_plan(plan, current)

    # ------------------------------------------------------------------ Algorithm 2

    def generate_schedule(self, jobs: dict[str, SchedulerJobInfo], machines: list[QGroupMachine]) -> QGroupPlan:
        """GenerateSchedule: Eq. (6) groups, then repeatedly the (group, machine) pair of lowest score."""
        queue = self._convert_jobs(jobs)
        runtimes = []
        for job in queue:
            fitting = [m for m in machines if job.qubits <= floor(self.params.eta * m.qubits)]
            if not fitting:
                raise ValueError(f"QuFlex: job '{job.id}' fits no machine.")
            runtimes.append(float(np.mean([self._runtime_callback(job, m) for m in fitting])))
        capacity = floor(self.params.eta * max(m.qubits for m in machines))
        groups = eq6_partition(queue, runtimes, capacity, self.params.alpha)

        assignments: dict[str, list[QGroupAssignment]] = {m.id: [] for m in machines}
        finish = {m.id: m.available_at for m in machines}
        while groups:
            best = None
            for index, group in enumerate(groups):
                for machine in machines:
                    if any(j.qubits > floor(self.params.eta * machine.qubits) for j in group):
                        continue
                    sched = self._group_schedule(group, machine)
                    score = finish[machine.id] + sched.duration
                    if self.params.fidelity_weight:
                        epst = min(self._fidelity_callback(j, machine, sched) for j in group)
                        score -= self.params.fidelity_weight * log(epst)
                    if best is None or score < best[0]:
                        best = (score, index, machine, sched)
            if best is None:
                raise ValueError("QuFlex: a group fits no machine.")
            _, index, machine, sched = best
            start = finish[machine.id]
            assignments[machine.id].append(QGroupAssignment(machine, sched, start, start + sched.duration))
            finish[machine.id] += sched.duration
            groups.pop(index)
        return QGroupPlan(assignments)

    def _group_schedule(self, group: tuple[QGroupJob, ...], machine: QGroupMachine) -> QGroupSchedule:
        """ParallelScheduler: QGroup's MILP for the group on the machine's type, cached."""
        key = (tuple((j.id, j.shots) for j in group), machine.type_key, machine.qubits)
        if key not in self._schedule_cache:
            times = [self._runtime_callback(j, machine) for j in group]
            try:
                sched = schedule(machine.qubits, group, times, self.params)
            except RuntimeError:  # MILP time limit without a proven optimum
                sched = fast_schedule(machine.qubits, group, times, self.params)
            self._schedule_cache[key] = sched
        return self._schedule_cache[key]

    # ------------------------------------------------------------------ Algorithm 1 helpers

    def engine_makespan(self, plan: QGroupPlan, jobs: dict[str, SchedulerJobInfo]) -> float:
        """The plan's makespan in the engine's time: per machine, each workload of each group
        is one batch as long as its longest member's processing time for the shots it runs."""
        longest = 0.0
        for machine_id, rows in plan.assignments.items():
            total = 0.0
            for assignment in rows:
                sched = assignment.schedule
                for members, bins in _workload_segments(sched):
                    total += max(
                        self._processing(jobs[sched.jobs[i].id], machine_id)
                        * min(bins * sched.delta / sched.jobs[i].shots, 1.0)
                        for i in members
                    )
            longest = max(longest, total)
        return longest

    def _processing(self, job: SchedulerJobInfo, machine_id: str) -> float:
        key = (job.job_info.require_name(), machine_id)
        if key not in self._processing_cache:
            self._processing_cache[key] = processing_time(job.job_info, self._machines[machine_id])
        return self._processing_cache[key]

    def free_slots(self, plan: QGroupPlan, machines: list[QGroupMachine], max_sub: int) -> int:
        """GetUtilization, Eq. (7): idle qubit slots of width max_sub over every group."""
        capacity = {m.id: m.qubits for m in machines}
        slots = 0
        for machine_id, rows in plan.assignments.items():
            for assignment in rows:
                used = sum(j.qubits for j in assignment.schedule.jobs)
                slots += max(capacity[machine_id] - used, 0) // max_sub
        return slots

    def try_cut(self, job: SchedulerJobInfo) -> list[int] | None:
        """TryCut: the two-subcircuit cut with the fewest subexperiments within budget."""
        name = job.job_info.require_name()
        if name not in self._cut_cache:
            self._cut_cache[name] = self._cheapest_cut(job)
        return self._cut_cache[name]

    def _cut(self, job: SchedulerJobInfo, sizes: list[int]) -> dict[str, SchedulerJobInfo]:
        """The job's subcircuits, generated once even if a rejected cut is tried again."""
        info = job.job_info
        name = info.require_name()
        if name not in self._generated:
            before = {field: getattr(info, field) for field in _CUT_FIELDS}
            children = SchedulingCutterHelper.cut_job(job, cluster_sizes=sizes)
            after = {field: getattr(info, field) for field in _CUT_FIELDS}
            self._generated[name] = (children, before, after)
        self._set_cut_fields(name, "after")
        return self._generated[name][0]

    def _set_cut_fields(self, name: str, state: str) -> None:
        """Put the parent's cut fields as they were before or after cutting it."""
        children, before, after = self._generated[name]
        info = next(iter(children.values())).job_info.parent_job
        for field, value in (before if state == "before" else after).items():
            setattr(info, field, value)

    @staticmethod
    def _cheapest_cut(job: SchedulerJobInfo) -> list[int] | None:
        if not SchedulingCutterHelper.can_cut(job):
            return None
        info = job.job_info
        n = info.width
        best = None
        for a in range(ceil(n / 2), n):
            plan = SchedulingCutterHelper.estimate_cut(job, [a, n - a])
            if plan is None or not SchedulingCutterHelper.within_budget(plan):
                continue
            key = (plan.num_subexperiments, a)
            if isfinite(plan.num_subexperiments) and (best is None or key < best[0]):
                best = (key, [a, n - a])
        return best[1] if best else None


def _replace(
    jobs: dict[str, SchedulerJobInfo], name: str, children: dict[str, SchedulerJobInfo]
) -> dict[str, SchedulerJobInfo]:
    """The jobs with `name` replaced by its subcircuits, in its place."""
    result = {}
    for key, value in jobs.items():
        if key == name:
            result.update(children)
        else:
            result[key] = value
    return result
