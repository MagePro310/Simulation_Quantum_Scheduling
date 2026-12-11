"""QCOEM: evolutionary multi-objective assignment of a batch of tasks to QPUs.

After Pham, Nguyen & Le-Trung, "QCOEM: Quantum Cloud Orchestration with Evolutionary
Multi-Objective Optimization" (arXiv:2607.25358). One round assigns a batch of M tasks
to N QNodes; each QNode runs one task at a time from a FIFO queue. NSGA-II (or NSGA-III)
minimises three objectives over the assignment, and an augmented achievement
scalarizing function (AASF) picks one schedule from the Pareto set.

    t_exec(i, j) = (sum of gate lengths on the critical path of task i on node j) x S_i  (1)
    H_j          = max(0, t_next_j - t_now)                                              (2)
    L_j(X)       = H_j + sum_i x_ij t_exec(i, j)                                         (3)
    f1(X)        = (1/N) sum_j L_j(X)                    mean completion time           (4)
    F(i, j)      = prod over operations g of i, readout included, of (1 - eps_gj)       (5)
    f2(X)        = (1/M) sum_i sum_j x_ij (1 - F(i, j))  mean error                     (6)
    f3(X)        = sqrt((1/N) sum_j (L_j(X) - f1(X))^2)  load imbalance                 (7)
    f'_k         = (f_k - f_k^min) / (f_k^max - f_k^min)                                (12)
    S(X)         = max_k (f'_k - z*_k)/w_k + rho sum_k (f'_k - z*_k)/w_k                (13)

Parameters from the paper: population 300, at most 1000 generations with pymoo's
DefaultMultiObjectiveTermination, two-point crossover with probability 0.9, bitflip-style
mutation, rho = 1e-4, Balanced weights w = [0.35, 0.45, 0.20] for [f1, f2, f3]; the
other presets are Speed-Focus [0.90, 0.05, 0.05], Quality-Focus [0.05, 0.90, 0.05] and
Load-Focus [0.05, 0.05, 0.90]. pymoo 0.6.1.5, as in the paper.

Choices where the paper leaves a value open, or where this environment differs:
- Offline batch: the whole workload is one round at t = 0, so H_j = 0 on every node.
- Encoding: an integer vector a (node index per task), as in the paper's Sec. III-B2.
  Its Sec. III-B1 also describes a one-hot matrix, but two-point crossover and bitflip
  on a flat one-hot matrix break C2 (one node per task); the vector satisfies C2 by
  construction. Initial vectors are sampled from the nodes each task fits ("valid
  assignment vectors", Algorithm 1). Mutation resets each gene with probability 1/M to
  a random node the task fits, the integer analogue of bitflip (the paper gives no
  rate). C3 (capacity) stays an inequality constraint under pymoo's constrained
  domination; with these operators it is never violated.
- t_exec is computed on the job compiled for the node exactly as the engine compiles it
  (`estimators.compile_alone`), with the backend's calibrated gate lengths; readout and
  the per-shot rep_delay are left out, as in Eq. (1). The engine charges both, so f1
  underestimates the real time (rep_delay dominates small circuits), as in the paper. A cut subcircuit (PreSchedulePhase cuts oversized jobs; QCOEM
  itself never cuts) runs every QPD subexperiment, so its t_exec is multiplied by their
  number. F uses the calibrated error of every operation of the compiled circuit,
  readout included (`estimators.success_probability`); T1/T2 enter no formula in the
  paper and none here.
- f_k^min and f_k^max for Eq. (12) are taken over the final Pareto set, and the ideal
  point z* is 0 after normalisation (the paper defines neither). An objective that is
  constant over the set normalises to 0.
- AASF is Eq. (13) as printed: each normalised objective is divided by its weight, so
  a larger w_k makes objective k less binding, the opposite of what the preset names
  suggest. Implemented literally; the paper's own numbers agree with it (Speed-Focus
  reports a higher MCT, 12.31 s, than Balanced, 7.49 s).
- NSGA-III reference directions: Das-Dennis with 12 partitions (91 directions for 3
  objectives); the paper does not give its own.
- Optimizer seed: the `seed` parameter (default 0), so a run is reproducible.
- Execution: one task per batch; tasks on a node run in input order (FIFO), each waiting
  for the previous one, so the engine never packs two tasks together.

Notation in the code (`_AssignmentProblem`, `aasf`):
    i, j           task index into `names`, node index into `machine_names`
    a (x_ij)       one row of pymoo's population matrix `X`: `X[p, i]` is task i's node;
                   the chosen one is `assignment`
    t_exec(i, j)   `exec_time[i, j]` (inf where i does not fit j), from `_estimates`
    1 - F(i, j)    `error[i, j]`.  Not pymoo's `out["F"]`, which holds the objectives
    L_j            `load[:, j]` in `objectives`;  H_j: not represented (always 0)
    f1, f2, f3     the columns `objectives` returns
    C3             `out["G"]`: qubits beyond the node's capacity
    w, rho, S(X)   `weights`, `rho`, `aasf`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultMultiObjectiveTermination
from pymoo.util.ref_dirs import get_reference_directions

from qsched.algorithms.common import queue_one_at_a_time
from qsched.algorithms.estimators import (
    DEFAULT_SHOTS,
    UNCALIBRATED_LAYER_TIME,
    compile_alone,
    critical_path_gate_time,
    fits,
    is_calibrated,
    representative_circuit,
    success_probability,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.utils.timing import num_circuit_runs

WEIGHT_PRESETS = {
    "balanced": (0.35, 0.45, 0.20),
    "speed": (0.90, 0.05, 0.05),
    "quality": (0.05, 0.90, 0.05),
    "load": (0.05, 0.05, 0.90),
}


class _ValidSampling(Sampling):
    """Each task on a uniformly random node it fits."""

    def __init__(self, choices: list[np.ndarray]):
        super().__init__()
        self.choices = choices

    def _do(self, problem: Problem, n_samples: int, **kwargs: Any) -> np.ndarray:
        random_state = kwargs.get("random_state") or np.random
        return np.column_stack([random_state.choice(c, size=n_samples) for c in self.choices])


class _ResetMutation(Mutation):
    """Reset each gene with probability prob_var to a random node the task fits."""

    def __init__(self, choices: list[np.ndarray], prob_var: float):
        super().__init__(prob=1.0)
        self.choices = choices
        self.prob_var = prob_var

    def _do(self, problem: Problem, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        random_state = kwargs.get("random_state") or np.random
        X = X.copy()
        mask = random_state.random(X.shape) < self.prob_var
        for i in range(X.shape[1]):
            rows = np.flatnonzero(mask[:, i])
            if rows.size:
                X[rows, i] = random_state.choice(self.choices[i], size=rows.size)
        return X


class _AssignmentProblem(Problem):
    """min [f1, f2, f3] over node-index vectors, subject to qubit capacity (C3)."""

    def __init__(self, exec_time: np.ndarray, error: np.ndarray, qubits: np.ndarray, capacity: np.ndarray):
        num_tasks, num_nodes = exec_time.shape
        super().__init__(n_var=num_tasks, n_obj=3, n_ieq_constr=1, xl=0, xu=num_nodes - 1, vtype=int)
        self.exec_time = exec_time
        self.error = error
        self.qubits = qubits
        self.capacity = capacity
        self.num_nodes = num_nodes

    def objectives(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=int)
        tasks = np.arange(X.shape[1])
        times = self.exec_time[tasks, X]  # (pop, M)
        load = np.zeros((X.shape[0], self.num_nodes))
        np.add.at(load, (np.repeat(np.arange(X.shape[0]), X.shape[1]), X.ravel()), times.ravel())
        f1 = load.mean(axis=1)
        f2 = self.error[tasks, X].mean(axis=1)
        f3 = np.sqrt(((load - f1[:, None]) ** 2).mean(axis=1))
        return np.column_stack([f1, f2, f3])

    def _evaluate(self, X: np.ndarray, out: dict[str, np.ndarray], *args: object, **kwargs: object) -> None:
        X = np.asarray(X, dtype=int)
        out["F"] = self.objectives(X)
        excess = np.maximum(self.qubits[None, :] - self.capacity[X], 0)
        out["G"] = excess.sum(axis=1, keepdims=True).astype(float)


def aasf(F: np.ndarray, weights: Sequence[float], rho: float = 1e-4) -> np.ndarray:
    """Eq. (13) on objectives normalised over F by Eq. (12), with z* = 0."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    low, high = F.min(axis=0), F.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    normalised = np.where(high > low, (F - low) / span, 0.0)
    terms = normalised / np.asarray(weights, dtype=float)
    return terms.max(axis=1) + rho * terms.sum(axis=1)


@register_algorithm("QCOEM")
class QCOEM:
    """NSGA-II/III over task-to-node assignments, AASF selection (arXiv:2607.25358)."""

    def __init__(
        self,
        moea: str = "nsga2",
        weights: str | Sequence[float] = "balanced",
        pop_size: int = 300,
        max_generations: int = 1000,
        crossover_prob: float = 0.9,
        rho: float = 1e-4,
        ref_partitions: int = 12,
        seed: int = 0,
    ):
        self.moea = moea.lower()
        if self.moea not in {"nsga2", "nsga3"}:
            raise ValueError(f"moea must be 'nsga2' or 'nsga3', got '{moea}'.")
        if isinstance(weights, str) and weights.lower() not in WEIGHT_PRESETS:
            raise ValueError(f"Unknown weight preset '{weights}'. Presets: {sorted(WEIGHT_PRESETS)}.")
        values = WEIGHT_PRESETS[weights.lower()] if isinstance(weights, str) else weights
        self.weights = tuple(float(w) for w in values)
        if len(self.weights) != 3 or min(self.weights) <= 0:
            raise ValueError(f"weights must be three positive numbers, got {values}.")
        self.pop_size = int(pop_size)
        self.max_generations = int(max_generations)
        self.crossover_prob = float(crossover_prob)
        self.rho = float(rho)
        self.ref_partitions = int(ref_partitions)
        self.seed = int(seed)
        self.last_result: dict | None = None

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Optimise the assignment with NSGA-II/III, pick one by AASF, queue tasks FIFO per node."""
        if not scheduler_job:
            return scheduler_job

        names = list(scheduler_job)
        machine_names = list(machines)
        exec_time, error = self._estimates(scheduler_job, machines, names, machine_names)
        qubits = np.array([representative_circuit(scheduler_job[n].job_info).num_qubits for n in names])
        capacity = np.array([machines[m].capacity for m in machine_names])
        choices = [np.flatnonzero(np.isfinite(exec_time[i])) for i in range(len(names))]
        for name, options in zip(names, choices, strict=True):
            if options.size == 0:
                raise ValueError(f"QCOEM: task '{name}' fits no QNode.")

        problem = _AssignmentProblem(np.where(np.isfinite(exec_time), exec_time, 0.0), error, qubits, capacity)
        assignment, front = self._optimise(problem, choices)
        self.last_result = {
            "assignment": dict(zip(names, (machine_names[j] for j in assignment), strict=True)),
            "objectives": problem.objectives(assignment[None, :])[0].tolist(),
            "pareto_size": len(front),
        }
        queue_one_at_a_time(scheduler_job, {n: machine_names[int(j)] for n, j in zip(names, assignment, strict=True)})
        return scheduler_job

    # ------------------------------------------------------------------
    # Estimates
    # ------------------------------------------------------------------

    @staticmethod
    def _estimates(
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
        names: Sequence[str],
        machine_names: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """t_exec (Eq. 1, inf where the task does not fit) and 1 - F (Eq. 5) per task and node."""
        exec_time = np.full((len(names), len(machine_names)), np.inf)
        error = np.ones((len(names), len(machine_names)))
        for i, name in enumerate(names):
            info: JobInfo = scheduler_job[name].job_info
            shots = info.shots or DEFAULT_SHOTS
            runs = num_circuit_runs(info)
            for j, machine_name in enumerate(machine_names):
                machine = machines[machine_name]
                if not fits(info, machine):
                    continue
                if is_calibrated(machine):
                    compiled = compile_alone(info, machine)
                    target = machine.quantum_machine.target
                    per_shot = critical_path_gate_time(compiled, target)
                    error[i, j] = 1.0 - success_probability(compiled, target)
                else:
                    per_shot = max(representative_circuit(info).depth(), 1) * UNCALIBRATED_LAYER_TIME
                    error[i, j] = 0.0
                exec_time[i, j] = per_shot * shots * runs
        return exec_time, error

    # ------------------------------------------------------------------
    # Optimisation and AASF selection
    # ------------------------------------------------------------------

    def _optimise(self, problem: _AssignmentProblem, choices: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        operators = dict(
            pop_size=self.pop_size,
            sampling=_ValidSampling(choices),
            crossover=TwoPointCrossover(prob=self.crossover_prob),
            mutation=_ResetMutation(choices, prob_var=1.0 / problem.n_var),
            eliminate_duplicates=True,
        )
        if self.moea == "nsga3":
            ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=self.ref_partitions)
            algorithm = NSGA3(ref_dirs=ref_dirs, **operators)
        else:
            algorithm = NSGA2(**operators)
        termination = DefaultMultiObjectiveTermination(n_max_gen=self.max_generations)
        result = minimize(problem, algorithm, termination, seed=self.seed, verbose=False)

        X = np.atleast_2d(np.asarray(result.X, dtype=int))
        F = np.atleast_2d(np.asarray(result.F, dtype=float))
        best = int(np.argmin(aasf(F, self.weights, self.rho)))
        return X[best], X
