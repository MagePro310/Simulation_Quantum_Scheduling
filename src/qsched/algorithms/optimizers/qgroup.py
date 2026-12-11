"""QGroup: job grouping by dynamic programming, then a MILP schedule per group.

After Orenstein & Chaudhary, "QGroup: Parallel Quantum Job Scheduling Using Dynamic
Programming" (QCE 2024); no reference code. Algorithms 1-4 of the paper, in order:

    1. partition   group jobs of similar runtime: interval DP over jobs sorted by runtime,
                   cost of a group = runtime spread + size penalty (Eqs. 4-5, `dissimilarity`)
    2. schedule    for one group on one machine type: a binary MILP that places the group's
                   shots in bins of delta shots, at most floor(eta Q) qubits per bin, and
                   minimises run time + an overhead d per change of workload
                   (`fast_schedule` is the greedy fallback, FastSchedule)
    3. assign      in queue order, send each job's group to the machine minimising
                   finish time - fidelity_weight x ln(min EPST of the group), then compress
    4. qgroup      group machines into types (same qubits, same runtimes) and call assign

`QGroup` (the registered algorithm) supplies the runtime and EPST callbacks from this
framework's compilation and turns the plan into a schedule; its docstring lists where it
follows the paper and where it adapts it.

Notation in the code:
    q_j, s_j          `QGroupJob.qubits`, `QGroupJob.shots`
    Q                 `QGroupMachine.qubits`, the qubits of a machine type
    eta, delta        `QGroupParameters.eta`, `.delta`; floor(eta Q) = `capacity`
    b_j               bins job j needs, ceil(s_j / delta) = `bins[j]` (`compute_bins`)
    B                 number of bins in the MILP horizon (`B` in `schedule` / `_solve`)
    X[j, t]           1 iff job j runs in bin t (MILP column `x(j, t)`; `QGroupSchedule.X`)
    W[j, t]           1 iff job j starts in bin t;  C[t]: 1 iff bin t keeps the previous
                      bin's workload;  D[t]: 1 iff bin t is empty (`_result`)
    T_j               per-shot runtime: the `runtime` callback (`QGroup._runtime_callback`)
    m, d              `runtime_scale` (0.748), `overhead` (1.8 s per workload change)
    alpha             `alpha`, the cost of a singleton group in `partition`
    EPST              the `fidelity` callback (`QGroup._fidelity_callback`)
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from math import ceil, exp, floor, gcd, isfinite, log

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import coo_matrix

from qsched.algorithms.common import merge_dependencies
from qsched.algorithms.estimators import compile_jobs, per_job_success_probability, representative_circuit
from qsched.algorithms.registry import register_algorithm
from qsched.core.execution import PreparedBatch
from qsched.core.job import DEFAULT_SHOTS, JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic

# ============================================================================
# QGroup Core Data Structures
# ============================================================================

def _positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class QGroupJob:
    """Job representation for QGroup algorithms."""
    id: str
    qubits: int
    shots: int

    def __post_init__(self) -> None:
        _positive_int(self.qubits, "qubits")
        _positive_int(self.shots, "shots")
        if not self.id:
            raise ValueError("job id must not be empty")


@dataclass(frozen=True)
class QGroupMachine:
    """Machine representation for QGroup algorithms."""
    id: str
    qubits: int
    type_key: Hashable
    available_at: float = 0.0

    def __post_init__(self) -> None:
        _positive_int(self.qubits, "qubits")
        hash(self.type_key)
        if not self.id or not isfinite(self.available_at) or self.available_at < 0:
            raise ValueError("invalid machine id or available_at")


@dataclass(frozen=True)
class QGroupParameters:
    """Parameters for QGroup algorithms."""
    alpha: float = 0.25
    delta: int = 1
    eta: float = 0.75
    runtime_scale: float = 0.748
    overhead: float = 1.8
    fidelity_weight: float = 1.0
    horizon: str = "safe"  # 'safe' or 'paper'
    time_limit: float | None = None
    max_variables: int = 2_000_000

    def __post_init__(self) -> None:
        _positive_int(self.delta, "delta")
        _positive_int(self.max_variables, "max_variables")
        if not isfinite(self.eta) or not 0 < self.eta <= 1:
            raise ValueError("eta must be in (0, 1]")
        for name in ("alpha", "overhead", "fidelity_weight"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isfinite(self.runtime_scale) or self.runtime_scale <= 0:
            raise ValueError("runtime_scale must be positive and finite")
        if self.horizon not in ("safe", "paper"):
            raise ValueError("horizon must be 'safe' or 'paper'")
        if self.time_limit is not None and (
            not isfinite(self.time_limit) or self.time_limit <= 0
        ):
            raise ValueError("time_limit must be positive and finite")


@dataclass
class QGroupSchedule:
    """Schedule result from QGroup algorithms."""
    jobs: tuple[QGroupJob, ...]
    delta: int
    bins: tuple[int, ...]
    X: np.ndarray
    W: np.ndarray
    C: np.ndarray  # 1 iff workload unchanged from preceding bin
    D: np.ndarray  # 1 iff bin is empty
    duration: float
    optimal: bool
    status: str


@dataclass
class QGroupAssignment:
    """Assignment of a schedule to a machine."""
    machine: QGroupMachine
    schedule: QGroupSchedule
    start: float
    finish: float


@dataclass
class QGroupPlan:
    """Complete scheduling plan across all machines."""
    assignments: dict[str, list[QGroupAssignment]]

    @property
    def makespan(self) -> float:
        """Finish time of the last workload on any machine."""
        return max((a.finish for rows in self.assignments.values() for a in rows), default=0.0)


# Type aliases for callbacks
RuntimeCallback = Callable[[QGroupJob, QGroupMachine], float]
FidelityCallback = Callable[[QGroupJob, QGroupMachine, QGroupSchedule], float]
Group = tuple[QGroupJob, ...]  # jobs scheduled together on one machine
Bins = tuple[int, ...]  # b_j: shot bins per job


# ============================================================================
# Algorithm 1: Partition (Dynamic Programming)
# ============================================================================

def dissimilarity(values: Sequence[float], total_jobs: int, machines: int) -> float:
    """Compute dissimilarity cost for a group of jobs (Equations 4-5)."""
    _positive_int(total_jobs, "total_jobs")
    _positive_int(machines, "machines")
    if not values or any(not isfinite(t) or t <= 0 for t in values):
        raise ValueError("runtimes must be positive and finite")
    c = min(machines, total_jobs)
    lo, hi = total_jobs // c, ceil(total_jobs / c)
    difference = max(lo - len(values), len(values) - hi) / lo
    z = exp(-difference)
    return max(values) / min(values) - 1 - z / (1 + z)


def partition(
    jobs: Sequence[QGroupJob],
    runtimes: Sequence[float],
    alpha: float = 0.25,
    machines: int = 1,
    total_jobs: int | None = None,
    cost: Callable[[Sequence[float]], float] | None = None
) -> list[tuple[QGroupJob, ...]]:
    """Algorithm 1: Interval DP for job partitioning, O(N^3) time and O(N^2) memory.

    Jobs are sorted by runtime; a group is a run of consecutive jobs in that order. A
    singleton costs `alpha`, a larger group `cost` of its runtimes (Eqs. 4-5 by default).
    """
    _validate_partition_inputs(jobs, runtimes, alpha)
    n = len(jobs)
    if not n:
        return []

    order = sorted(range(n), key=lambda i: runtimes[i])
    ordered = tuple(jobs[i] for i in order)
    times = [runtimes[i] for i in order]

    if cost is None:
        total = n if total_jobs is None else total_jobs
        cost = lambda ts: dissimilarity(ts, total, machines)

    cut = _interval_dp(times, alpha, cost)
    return _groups_from_cuts(cut, ordered)


def _validate_partition_inputs(jobs: Sequence[QGroupJob], runtimes: Sequence[float], alpha: float) -> None:
    """Reject mismatched lengths, duplicate ids, a negative alpha or non-positive runtimes."""
    if len(jobs) != len(runtimes):
        raise ValueError("jobs and runtimes have different lengths")
    if len({j.id for j in jobs}) != len(jobs):
        raise ValueError("duplicate job ids")
    if not isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be nonnegative and finite")
    if any(not isfinite(t) or t <= 0 for t in runtimes):
        raise ValueError("runtimes must be positive and finite")


def _interval_dp(times: list[float], alpha: float, cost: Callable[[Sequence[float]], float]) -> np.ndarray:
    """cut[start, length]: where the cheapest grouping of that run splits (0: one group)."""
    n = len(times)
    dp = np.full((n, n + 1), np.inf)
    cut = np.zeros((n, n + 1), dtype=int)
    dp[:, 1] = alpha

    for length in range(2, n + 1):
        for start in range(n - length + 1):
            dp[start, length] = cost(times[start:start + length])
            if not isfinite(dp[start, length]):
                raise ValueError("dissimilarity must be finite")
            for k in range(1, length):
                candidate = dp[start, k] + dp[start + k, length - k]
                if candidate < dp[start, length]:
                    dp[start, length], cut[start, length] = candidate, k
    return cut


def _groups_from_cuts(cut: np.ndarray, ordered: Group) -> list[Group]:
    """Follow the DP's split points from the whole run down to its groups."""
    groups: list[Group] = []
    stack = [(0, len(ordered))]
    while stack:
        start, length = stack.pop()
        k = int(cut[start, length])
        if k == 0:
            groups.append(ordered[start:start + length])
        else:
            stack.extend([(start + k, length - k), (start, k)])
    return groups


# ============================================================================
# Algorithm 2: Schedule (MILP Optimization)
# ============================================================================

def compute_bins(
    Q: int, shots: Sequence[int], qubits: Sequence[int], delta: int = 1, eta: float = 1.0
) -> tuple[int, Bins, int, int]:
    """Helper to compute bins and capacity."""
    _positive_int(Q, "Q")
    _positive_int(delta, "delta")
    if not isfinite(eta) or not 0 < eta <= 1:
        raise ValueError("eta must be in (0,1]")
    if len(shots) != len(qubits):
        raise ValueError("shots and qubits have different lengths")
    for s, q in zip(shots, qubits, strict=True):
        _positive_int(s, "shots")
        _positive_int(q, "qubits")

    capacity = floor(eta * Q)
    if any(q > capacity for q in qubits):
        raise ValueError("a job exceeds floor(eta * Q)")
    if not shots:
        return delta, (), 0, capacity

    delta = max(delta, reduce(gcd, shots))
    bins = tuple((s + delta - 1) // delta for s in shots)
    estimate = ceil(sum(qubits) / (eta * Q)) * max(bins)
    return delta, bins, estimate, capacity


def _result(
    jobs: Sequence[QGroupJob], delta: int, bins: Bins, X: np.ndarray, times: Sequence[float], p: QGroupParameters,
    optimal: bool, status: str,
) -> QGroupSchedule:
    """Create a Schedule result from MILP solution."""
    X = np.asarray(X, dtype=np.int8)
    X = X[:, X.any(axis=0)]
    previous = np.pad(X[:, :-1], ((0, 0), (1, 0))) if X.shape[1] else X.copy()
    W = ((X == 1) & (previous == 0)).astype(np.int8)
    C = np.all(X == previous, axis=0).astype(np.int8)
    D = (~X.any(axis=0)).astype(np.int8)
    duration = (p.runtime_scale * float(np.mean(times)) * delta * int((1-D).sum())
                + p.overhead * int((1-C).sum())) if jobs else 0.0
    return QGroupSchedule(tuple(jobs), delta, bins, X, W, C, D, duration, optimal, status)


def _inputs(
    Q: int, jobs: Sequence[QGroupJob], runtimes: Sequence[float], p: QGroupParameters
) -> tuple[int, Bins, int, int]:
    """Validate inputs and compute bins."""
    if len(jobs) != len(runtimes) or len({j.id for j in jobs}) != len(jobs):
        raise ValueError("length mismatch or duplicate job ids")
    if any(not isfinite(t) or t <= 0 for t in runtimes):
        raise ValueError("runtimes must be positive and finite")
    return compute_bins(Q, [j.shots for j in jobs], [j.qubits for j in jobs], p.delta, p.eta)


def fast_schedule(
    Q: int,
    jobs: Sequence[QGroupJob],
    runtimes: Sequence[float],
    p: QGroupParameters = QGroupParameters()
) -> QGroupSchedule:
    """Algorithm 2 FastSchedule: first-fit greedy placement."""
    delta, bins, _, capacity = _inputs(Q, jobs, runtimes, p)
    horizon = sum(bins)
    if len(jobs) * horizon > p.max_variables:
        raise ValueError("greedy matrix too large; increase delta or max_variables")

    X = np.zeros((len(jobs), horizon), dtype=np.int8)
    load = np.zeros(horizon, dtype=int)

    for i, (job, b) in enumerate(zip(jobs, bins, strict=True)):
        for start in range(horizon - b + 1):
            if np.all(load[start:start+b] + job.qubits <= capacity):
                X[i, start:start+b] = 1
                load[start:start+b] += job.qubits
                break
        else:
            raise RuntimeError("internal error: serial horizon must be feasible")

    return _result(jobs, delta, bins, X, runtimes, p, False, "greedy")


def _solve(
    jobs: Sequence[QGroupJob], times: Sequence[float], p: QGroupParameters, delta: int, bins: Bins, capacity: int,
    B: int,
) -> QGroupSchedule | None:
    """Solve the binary MILP of one group over B bins (None if it is infeasible).

    Columns: for each job, one start variable per feasible first bin (from `offsets[i]`);
    then X (x0: job i runs in bin t), A (a0: bin t is in use) and C (c0: bin t changes
    workload). The objective charges every bin in use its run time and every change d.
    """
    n = len(jobs)
    offsets: list[int] = []
    count = 0
    for b in bins:
        offsets.append(count)
        count += B - b + 1
    x0, a0, c0 = count, count + n * B, count + n * B + B
    size = c0 + B

    if size > p.max_variables:
        raise ValueError(f"MILP needs {size} variables; increase delta or max_variables")

    rows = _bilp_constraints(jobs, bins, capacity, B, offsets, x0, a0, c0)

    objective = np.zeros(size)
    objective[a0:c0] = p.runtime_scale * float(np.mean(times)) * delta
    objective[c0:] = p.overhead
    matrix = coo_matrix((rows.data, (rows.rows, rows.cols)), shape=(len(rows.lower), size)).tocsc()

    options: dict[str, float] = {"mip_rel_gap": 0.0}
    if p.time_limit is not None:
        options["time_limit"] = p.time_limit

    fit = milp(objective, integrality=np.ones(size), bounds=Bounds(0, 1),
               constraints=LinearConstraint(matrix, rows.lower, rows.upper), options=options)
    return _schedule_from_fit(fit, jobs, delta, bins, times, p, B, x0, a0)


class _Constraints:
    """Sparse constraint rows for scipy's milp, in the order they are added."""

    def __init__(self) -> None:
        self.rows: list[int] = []
        self.cols: list[int] = []
        self.data: list[float] = []
        self.lower: list[float] = []
        self.upper: list[float] = []

    def add(self, terms: Iterable[tuple[int, float]], lo: float = -np.inf, hi: float = np.inf) -> None:
        r = len(self.lower)
        for col, val in terms:
            self.rows.append(r)
            self.cols.append(col)
            self.data.append(val)
        self.lower.append(lo)
        self.upper.append(hi)


def _bilp_constraints(
    jobs: Sequence[QGroupJob], bins: Bins, capacity: int, B: int, offsets: list[int], x0: int, a0: int, c0: int
) -> _Constraints:
    """Each job starts once and runs b_j consecutive bins; then, per bin, capacity and
    the links between X, A (bin in use, bins used first) and C (workload change)."""
    n = len(jobs)
    rows = _Constraints()
    constraint = rows.add

    def x(i: int, t: int) -> int:
        return x0 + i * B + t

    for i, b in enumerate(bins):
        constraint([(offsets[i] + s, 1) for s in range(B-b+1)], 1, 1)
        for t in range(B):
            terms = [(x(i, t), 1)] + [(offsets[i]+s, -1)
                     for s in range(max(0, t-b+1), min(t, B-b)+1)]
            constraint(terms, 0, 0)

    for t in range(B):
        constraint([(x(i, t), job.qubits) for i, job in enumerate(jobs)], hi=capacity)
        constraint([(a0+t, 1)] + [(x(i,t), -1) for i in range(n)], hi=0)
        for i in range(n):
            constraint([(x(i,t), 1), (a0+t, -1)], hi=0)
            prev = [(x(i,t-1), -1)] if t else []
            constraint([(x(i,t), 1), (c0+t, -1), (a0+t, 1)] + prev, hi=1)
            prev = [(x(i,t-1), 1)] if t else []
            constraint([(x(i,t), -1), (c0+t, -1), (a0+t, 1)] + prev, hi=1)
        if t:
            constraint([(a0+t, 1), (a0+t-1, -1)], hi=0)
    return rows


def _schedule_from_fit(
    fit: OptimizeResult, jobs: Sequence[QGroupJob], delta: int, bins: Bins, times: Sequence[float],
    p: QGroupParameters, B: int, x0: int, a0: int,
) -> QGroupSchedule | None:
    """The schedule from scipy's milp result: None if infeasible, raise if no point in time."""
    if fit.status == 2:
        return None
    if fit.x is None:
        # Time limit before any feasible point: the caller falls back to FastSchedule
        raise _NoSolutionInTime(fit.message)
    if fit.status not in (0, 1):
        raise RuntimeError(f"MILP failed: {fit.message}")

    X = np.rint(fit.x[x0:a0]).astype(np.int8).reshape(len(jobs), B)
    if fit.status == 1:   # time limit: best schedule found, not proven optimal
        return _result(jobs, delta, bins, X, times, p, False, "time limit")
    return _result(jobs, delta, bins, X, times, p, True,
                   "optimal" if p.horizon == "safe" else "optimal within heuristic horizon")


class _NoSolutionInTime(RuntimeError):
    """The MILP hit its time limit before finding any feasible schedule."""


def schedule(
    Q: int,
    jobs: Sequence[QGroupJob],
    runtimes: Sequence[float],
    p: QGroupParameters = QGroupParameters()
) -> QGroupSchedule:
    """Algorithm 2 Schedule: exact MILP optimization."""
    delta, bins, estimate, capacity = _inputs(Q, jobs, runtimes, p)
    if not jobs:
        return _result(jobs, delta, bins, np.zeros((0, 0)), runtimes, p, True, "empty")

    greedy = fast_schedule(Q, jobs, runtimes, p)
    B = sum(bins) if p.horizon == "safe" else min(estimate, greedy.X.shape[1])

    while True:
        try:
            result = _solve(jobs, runtimes, p, delta, bins, capacity, B)
        except _NoSolutionInTime:
            # The paper bounds the BINLP with FastSchedule; when the solver finds nothing
            # within time_limit, that greedy schedule is used
            return greedy
        if result is not None:
            return result
        if B >= sum(bins):
            raise RuntimeError("MILP infeasible despite a feasible serial schedule")
        B = max(B + 1, greedy.X.shape[1])


# ============================================================================
# Algorithm 3: Assign (Greedy Machine Selection)
# ============================================================================

def assign(
    machine_types: Sequence[Sequence[QGroupMachine]],
    queue: Sequence[QGroupJob],
    runtime: RuntimeCallback,
    fidelity: FidelityCallback,
    p: QGroupParameters = QGroupParameters(),
    compress: bool = True
) -> QGroupPlan:
    """Algorithm 3: Queue-priority greedy machine selection with compression.

    Machines of one type share qubit count and runtimes. Jobs are grouped per type
    (Algorithm 1) and each group gets a workload schedule (Algorithm 2). Then, in queue
    order, the next unassigned job's group goes to the machine minimising

        score = finish time - fidelity_weight * ln(min EPST of the group on that machine)

    and the other types regroup their remaining jobs. With `compress`, each machine's
    groups are finally regrouped together and rescheduled back to back.
    """
    machines = [m for kind in machine_types for m in kind]
    _validate_assign_inputs(machine_types, machines, queue)
    times = _runtime_table(machine_types, queue, runtime)

    eligible = {k: [j for j in queue if j.qubits <= floor(p.eta * kind[0].qubits)]
                for k, kind in enumerate(machine_types)}
    if any(not any(j in group for group in eligible.values()) for j in queue):
        raise ValueError("at least one job cannot fit any machine under eta")

    result: dict[str, list[QGroupAssignment]] = {m.id: [] for m in machines}
    available = {m.id: m.available_at for m in machines}
    remaining = {j.id for j in queue}
    groups: dict[int, list[Group]] = {}
    schedules: dict[int, dict[tuple[str, ...], QGroupSchedule]] = {}

    def rebuild(k: int) -> None:
        """Regroup type k's remaining eligible jobs and schedule each group."""
        jobs = [j for j in eligible[k] if j.id in remaining]
        groups[k] = partition(jobs, [times[k,j.id] for j in jobs], p.alpha,
                              len(machines), total_jobs=max(1, len(remaining)))
        schedules[k] = {tuple(j.id for j in g): schedule(machine_types[k][0].qubits, g,
                          [times[k,j.id] for j in g], p) for g in groups[k]}

    for k in range(len(machine_types)):
        rebuild(k)

    for job in queue:
        if job.id not in remaining:
            continue
        candidates = _scored_candidates(job, machine_types, groups, schedules, available, fidelity, p)
        _, chosen, machine, group, sched = min(candidates, key=lambda c: c[0])
        start = available[machine.id]
        result[machine.id].append(QGroupAssignment(machine, sched, start, start+sched.duration))
        available[machine.id] += sched.duration
        remaining.difference_update(j.id for j in group)
        groups[chosen].remove(group)

        for k in range(len(machine_types)):
            if k != chosen:
                rebuild(k)

    if compress:
        _compress(result, machine_types, times, p)
    return QGroupPlan(result)


def _scored_candidates(
    job: QGroupJob,
    machine_types: Sequence[Sequence[QGroupMachine]],
    groups: dict[int, list[Group]],
    schedules: dict[int, dict[tuple[str, ...], QGroupSchedule]],
    available: dict[str, float],
    fidelity: FidelityCallback,
    p: QGroupParameters,
) -> list[tuple[float, int, QGroupMachine, Group, QGroupSchedule]]:
    """(score, type index, machine, group, schedule) for every machine that could take the
    job's group: finish time - fidelity_weight x ln(min EPST of the group)."""
    candidates: list[tuple[float, int, QGroupMachine, Group, QGroupSchedule]] = []
    for k, kind in enumerate(machine_types):
        group = next((g for g in groups[k] if job in g), None)
        if group is None:
            continue
        sched = schedules[k][tuple(j.id for j in group)]
        for machine in kind:
            probabilities = [fidelity(j, machine, sched) for j in group]
            if any(not isfinite(v) or not 0 < v <= 1 for v in probabilities):
                raise ValueError("fidelity callback must return EPST in (0,1]")
            finish = available[machine.id] + sched.duration
            score = finish - p.fidelity_weight * log(min(probabilities))
            candidates.append((score, k, machine, group, sched))
    return candidates


def _validate_assign_inputs(
    machine_types: Sequence[Sequence[QGroupMachine]], machines: Sequence[QGroupMachine], queue: Sequence[QGroupJob]
) -> None:
    """Reject empty types, duplicate ids, and jobs without machines."""
    if any(not kind for kind in machine_types):
        raise ValueError("empty machine type")
    if len({m.id for m in machines}) != len(machines):
        raise ValueError("duplicate machine ids")
    if len({j.id for j in queue}) != len(queue):
        raise ValueError("duplicate job ids")
    if queue and not machines:
        raise ValueError("no machines")


def _runtime_table(
    machine_types: Sequence[Sequence[QGroupMachine]], queue: Sequence[QGroupJob], runtime: RuntimeCallback
) -> dict[tuple[int, str], float]:
    """(type index, job id) -> runtime, checking that a type's machines agree."""
    times: dict[tuple[int, str], float] = {}
    for k, kind in enumerate(machine_types):
        if any(m.qubits != kind[0].qubits for m in kind):
            raise ValueError("machines in a type must have equal qubit counts")
        for j in queue:
            values = [runtime(j, m) for m in kind]
            if any(not isfinite(t) or t <= 0 for t in values):
                raise ValueError("runtime callback must return positive finite seconds")
            if any(t != values[0] for t in values):
                raise ValueError("type_key groups machines with different runtimes")
            times[k, j.id] = values[0]
    return times


def _compress(
    result: dict[str, list[QGroupAssignment]],
    machine_types: Sequence[Sequence[QGroupMachine]],
    times: dict[tuple[int, str], float],
    p: QGroupParameters,
) -> None:
    """Regroup all jobs of each machine holding several groups, and run them back to back."""
    for k, kind in enumerate(machine_types):
        for machine in kind:
            if len(result[machine.id]) <= 1:
                continue
            jobs = [j for a in result[machine.id] for j in a.schedule.jobs]
            regrouped = partition(jobs, [times[k,j.id] for j in jobs], p.alpha, 1)
            replacements: list[QGroupAssignment] = []
            start = machine.available_at
            for group in regrouped:
                sched = schedule(machine.qubits, group, [times[k,j.id] for j in group], p)
                replacements.append(QGroupAssignment(machine, sched, start, start+sched.duration))
                start += sched.duration
            result[machine.id] = replacements


# ============================================================================
# Algorithm 4: QGroup (Main Entry Point)
# ============================================================================

def qgroup(
    machines: Sequence[QGroupMachine],
    queue: Sequence[QGroupJob],
    runtime: RuntimeCallback,
    fidelity: FidelityCallback,
    p: QGroupParameters = QGroupParameters(),
    compress: bool = True
) -> QGroupPlan:
    """Algorithm 4: Group machine types and call assign."""
    types: dict[tuple[Hashable, int], list[QGroupMachine]] = {}
    for machine in machines:
        types.setdefault((machine.type_key, machine.qubits), []).append(machine)
    return assign(list(types.values()), queue, runtime, fidelity, p, compress)


# ============================================================================
# Framework Integration
# ============================================================================

# Compilations for runtimes and EPST use estimators.ESTIMATE_SEED; the execution phase
# compiles every batch again with the run's own seed.
# Per-shot runtime proxy (seconds per layer) for a machine without calibration data
_UNCALIBRATED_LAYER_TIME = 1e-7


def _workload_segments(schedule: QGroupSchedule) -> list[tuple[list[int], int]]:
    """Split a schedule into its workloads: maximal runs of bins with the same job set.

    Returns (job indices, bin count per job index) per workload, in time order. Every
    change of workload is a point where QGroup's model pays the overhead d.
    """
    X = schedule.X
    segments: list[tuple[list[int], list[int]]] = []
    previous = None
    for t in range(X.shape[1]):
        column = tuple(int(v) for v in X[:, t])
        if not any(column):
            previous = None
            continue
        if column != previous:
            segments.append(([i for i, v in enumerate(column) if v], []))
            previous = column
        segments[-1][1].append(t)
    return [(members, len(bins)) for members, bins in segments]


@register_algorithm("QGroup")
class QGroup:
    """QGroup (Orenstein & Chaudhary, QCE 2024) integrated with the framework.

    Following the paper:
    - Per-shot runtime T (Sec. V-A): the job compiled for the machine type, with the
      calibrated durations of all its gates and measurements added up ("computed
      naively by adding the estimated runtime for each gate"). The objective scales it
      by m = runtime_scale = 0.748 and charges d = overhead = 1.8 s per workload
      change, the regression values the paper fitted on IBM Kyoto and Osaka.
    - Fidelity (Sec. IV-D): EPST as in QuCloud+, the product of (1 - error) over the
      job's gates and measurements on the physical qubits it gets when compiled
      together with the jobs of its workload; a job in several workloads takes the
      lowest. Machines are ranked by finish time - ln(min EPST of the group).
    - Execution follows the BILP matrix X: each workload is one batch, run in order
      on its machine, and a job spanning several workloads is split into shot shards,
      one per workload.

    Adaptations to this framework:
    - eta defaults to 1.0, not the paper's 0.75: the devices here have 5 qubits, so
      0.75 would forbid every 4- and 5-qubit job the other algorithms run. Crosstalk
      is modelled by the execution phase, so packing a machine full still costs fidelity.
    - A cut subcircuit runs every one of its r QPD subexperiments for each shot, so its
      per-shot runtime is r times that of one subexperiment circuit.
    - The workload-change overhead d is part of QGroup's own objective only; the
      execution phase charges no such overhead to any algorithm.
    - Each BINLP has a time limit (`time_limit`, 30 s; the paper states none). On
      reaching it the best schedule found is used, or FastSchedule (Alg. 2) if none.
    - The paper's simulation gives every scheduler a window of 50 queued jobs to keep
      scheduling fast; here QGroup sees the whole batch (at most 64 jobs).
    """

    def __init__(
        self,
        alpha: float = 0.25,
        delta: int = 1,
        eta: float = 1.0,
        runtime_scale: float = 0.748,
        overhead: float = 1.8,
        fidelity_weight: float = 1.0,
        time_limit: float | None = 30.0,
    ):
        """Initialize QGroup with configurable parameters."""
        self.params = QGroupParameters(
            alpha=alpha,
            delta=delta,
            eta=eta,
            runtime_scale=runtime_scale,
            overhead=overhead,
            fidelity_weight=fidelity_weight,
            time_limit=time_limit,
        )
        self._jobs: dict[str, SchedulerJobInfo] = {}
        self._machines: dict[str, MachineCharacteristic] = {}
        self._runtime_cache: dict[tuple[str, str], float] = {}
        self._epst_cache: dict[tuple[str, frozenset], dict[str, float]] = {}

    def bind(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> None:
        """Give the runtime and EPST callbacks the jobs and machines they estimate for."""
        self._jobs = scheduler_job
        self._machines = machines
        self._runtime_cache = {}
        self._epst_cache = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Execute QGroup and return the jobs, or their shot shards, to run."""
        if not scheduler_job:
            return scheduler_job

        self.bind(scheduler_job, machines)
        plan = qgroup(
            machines=self._convert_machines(machines),
            queue=self._convert_jobs(scheduler_job),
            runtime=self._runtime_callback,
            fidelity=self._fidelity_callback,
            p=self.params,
            compress=True,
        )
        return self._apply_plan(plan, scheduler_job)

    def _convert_jobs(self, scheduler_job: dict[str, SchedulerJobInfo]) -> list[QGroupJob]:
        """Convert framework jobs to QGroup format."""
        qgroup_jobs = []
        for job_name, job in scheduler_job.items():
            job_info = job.job_info
            qubits = job_info.width
            shots = job_info.shots if job_info.shots is not None else DEFAULT_SHOTS
            qgroup_jobs.append(QGroupJob(id=job_name, qubits=qubits, shots=shots))
        return qgroup_jobs

    def _convert_machines(self, machines: dict[str, MachineCharacteristic]) -> list[QGroupMachine]:
        """Convert framework machines to QGroup format."""
        return [
            QGroupMachine(id=name, qubits=machine.capacity, type_key=machine.name, available_at=0.0)
            for name, machine in machines.items()
        ]

    # ------------------------------------------------------------------
    # Runtime (Sec. V-A) and EPST (Sec. IV-D)
    # ------------------------------------------------------------------

    @staticmethod
    def _compiled(machine: MachineCharacteristic, jobs: dict[str, JobInfo]) -> PreparedBatch:
        """Compile jobs together exactly as the execution phase composes a batch."""
        return compile_jobs(machine, jobs)

    def _runtime_callback(self, job: QGroupJob, machine: QGroupMachine) -> float:
        """Per-shot runtime T in seconds: calibrated gate times added up (paper Sec. V-A)."""
        key = (job.id, machine.id)
        if key not in self._runtime_cache:
            info = self._jobs[job.id].job_info
            framework_machine = self._machines[machine.id]
            backend = framework_machine.quantum_machine
            circuit = representative_circuit(info)
            too_wide = circuit.num_qubits > min(
                framework_machine.capacity, getattr(backend, "num_qubits", framework_machine.capacity)
            )
            if backend is None or getattr(backend, "target", None) is None or too_wide:
                # Algorithm 4 asks for every job on every machine type; a job wider than
                # the machine is never eligible there, so a proxy is enough
                seconds = max(circuit.depth(), 1) * _UNCALIBRATED_LAYER_TIME
            else:
                compiled = self._compiled(framework_machine, {job.id: info.__class__(
                    job_name=job.id, circuit=circuit, num_qubits=circuit.num_qubits
                )}).transpiled_circuit
                seconds = 0.0
                for instruction in compiled.data:
                    name = instruction.operation.name
                    if name in ("delay", "barrier"):
                        continue
                    qargs = tuple(compiled.find_bit(q).index for q in instruction.qubits)
                    try:
                        seconds += backend.target[name][qargs].duration or 0.0
                    except (KeyError, TypeError):
                        continue
                seconds = max(seconds, _UNCALIBRATED_LAYER_TIME)
            from qsched.utils.timing import num_circuit_runs
            self._runtime_cache[key] = seconds * num_circuit_runs(info)
        return self._runtime_cache[key]

    def _workload_epst(self, machine_id: str, job_ids: frozenset) -> dict[str, float]:
        """EPST of every job in one workload, compiled together on the machine."""
        key = (machine_id, job_ids)
        if key in self._epst_cache:
            return self._epst_cache[key]

        jobs = {}
        for job_id in (job_id for job_id in self._jobs if job_id in job_ids):
            info = self._jobs[job_id].job_info
            circuit = representative_circuit(info)
            jobs[job_id] = info.__class__(job_name=job_id, circuit=circuit, num_qubits=circuit.num_qubits)
        self._epst_cache[key] = per_job_success_probability(self._machines[machine_id], jobs)
        return self._epst_cache[key]

    def _fidelity_callback(self, job: QGroupJob, machine: QGroupMachine, schedule: QGroupSchedule) -> float:
        """EPST of the job (QuCloud+ definition), lowest over the workloads it runs in."""
        index = next(i for i, j in enumerate(schedule.jobs) if j.id == job.id)
        values = []
        for members, _ in _workload_segments(schedule):
            if index in members:
                job_ids = frozenset(schedule.jobs[i].id for i in members)
                values.append(self._workload_epst(machine.id, job_ids)[job.id])
        return max(min(values, default=1.0), 1e-12)

    # ------------------------------------------------------------------
    # Execution according to X
    # ------------------------------------------------------------------

    def _apply_plan(
        self,
        plan: QGroupPlan,
        scheduler_job: dict[str, SchedulerJobInfo],
    ) -> dict[str, SchedulerJobInfo]:
        """Turn each workload of the plan into one batch on its machine.

        Workloads run in plan order on their machine, each waiting for the previous
        one (a barrier, as in FFD). A job running in k > 1 workloads is split into k
        shot shards, one per workload, with delta shots per bin; any extra shots from
        rounding up to whole bins come off its last shard.
        """
        from qsched.pipeline.schedule.shots import ShotDistributionHelper

        scheduled: dict[str, SchedulerJobInfo] = {}
        for machine_name, assignments in plan.assignments.items():
            previous_members: list[JobInfo] = []
            dispatch_order = 0
            for assignment in sorted(assignments, key=lambda a: a.start):
                sched = assignment.schedule
                segments = _workload_segments(sched)

                # Shots each job runs in each of its workloads
                shares: dict[int, list[tuple[int, int]]] = {}
                for k, (members, bins) in enumerate(segments):
                    for i in members:
                        shares.setdefault(i, []).append((k, bins * sched.delta))
                pieces: dict[tuple[int, int], tuple[str, SchedulerJobInfo]] = {}
                for i, parts in shares.items():
                    name = sched.jobs[i].id
                    s_job = scheduler_job[name]
                    requested = s_job.job_info.shots or DEFAULT_SHOTS
                    shots = [n for _, n in parts]
                    shots[-1] -= sum(shots) - requested
                    kept = [(k, n) for (k, _), n in zip(parts, shots, strict=True) if n > 0]
                    if len(kept) == 1:
                        pieces[(i, kept[0][0])] = (name, s_job)
                        continue
                    shards = ShotDistributionHelper.split_shots(s_job, [n for _, n in kept])
                    for (k, _), shard in zip(kept, shards.items(), strict=True):
                        pieces[(i, k)] = shard

                for k, (members, _) in enumerate(segments):
                    segment = [pieces[(i, k)] for i in members if (i, k) in pieces]
                    for name, piece in segment:
                        piece.assigned_machine = machine_name
                        piece.dispatch_order = dispatch_order
                        piece.depends_on = merge_dependencies(piece.depends_on or [], previous_members)
                        scheduled[name] = piece
                    previous_members = [piece.job_info for _, piece in segment]
                    dispatch_order += 1
        return scheduled
