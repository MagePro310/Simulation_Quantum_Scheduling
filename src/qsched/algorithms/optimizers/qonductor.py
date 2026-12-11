"""Qonductor: NSGA-II over job-to-QPU assignments, fidelity vs job completion time.

After Giortamis et al., "Qonductor: A Cloud Orchestrator for Quantum Computing"
(SC '25, arXiv:2408.04312), its quantum scheduler only (not the classical scheduler,
Kubernetes or error mitigation). Each scheduling cycle collects queued jobs, NSGA-II
(pymoo) builds a Pareto front over x = (x_1..x_N), x_i the QPU of job i, and a
multi-criteria decision step picks one schedule by pseudo-weights:

    min f1(x) = (1/N) sum_i ( w_{x_i} + sum_k t_{k,x_k} [x_i = x_k] )   mean JCT     (1)
    min f2(x) = (1/N) sum_i ( 1 - f_{i,x_i} )                         mean error
    s.t. q_i - s_{x_i} <= 0                                            capacity
    w_i(x) = ((f_i^max - f_i(x)) / (f_i^max - f_i^min))
             / sum_m ((f_m^max - f_m(x)) / (f_m^max - f_m^min))                     (2)
    chosen: the Pareto solution whose pseudo-weights are closest to the preference P

Operators as the paper describes them: random integer sampling, crossover simulated on
real values with an exponential-type distribution (SBX) and mutation from a polynomial
distribution (PM), rounded to integers: pymoo's documented integer recipe. pymoo's
sliding-window DefaultMultiObjectiveTermination. A cycle closes at 100 queued jobs.

Choices where the paper leaves a value open, or where this environment differs:
- Offline batch: all jobs are queued at t = 0. Jobs form cycles of `cycle_size` (100,
  the paper's default trigger) in FIFO order; w_q of a cycle is the time already
  assigned to QPU q by earlier cycles (0 for the first). Workloads here have at most
  100 jobs, so normally there is one cycle.
- t and f: the paper predicts them with a regression model trained on 7,000 IBM job
  runs, which is not available. Its own baseline estimator is used instead ("traverse
  the DAG, multiply errors, sum gate times"): f is the product of (1 - calibrated
  error) over the job compiled for the QPU, readout included (`estimators.
  success_probability`), and t is the engine's run time of the job on the QPU
  (`estimators.processing_time`: shots x (duration + rep_delay), per subexperiment).
  Templates average calibration over QPUs of one model; here every QPU is its own model.
- Unset by the paper: population 100 (pymoo's default), at most 1000 generations,
  SBX and PM with probability 1.0 and eta 3.0 (pymoo's integer example), seed 0.
  Capacity is a constraint under pymoo's constrained domination; no repair.
- Selection: pymoo's PseudoWeights rule (L1 distance to P), the library the paper uses;
  an objective constant over the front counts as fully satisfied. P = (p_JCT, p_error),
  default (0.5, 0.5), the paper's balanced setting.
- Jobs that fit no QPU would be dropped by the paper's pre-processing; here that is an
  error, since PreSchedulePhase already cuts or rejects such jobs.
- Execution: one job at a time per QPU (the paper leaves multi-programming to future
  work), FIFO in input order within a QPU.

Notation in the code (`_CycleProblem`, `pseudo_weight_choice`):
    x              one row of pymoo's population matrix `X`: `X[p, i]` is job i's QPU
                   (index into `qpus`); the chosen one is `x`
    t_{k,q}        `exec_time[k, q]`;  1 - f_{i,q}: `error[i, q]`
    w_q            `waiting[q]`: time assigned to QPU q by earlier cycles
    q_i, s_q       `qubits[i]`, `capacity[q]`
    f1, f2         the columns `objectives` returns (mean JCT, mean error)
    P              `preference`;  cycle trigger: `cycle_size`
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultMultiObjectiveTermination

from qsched.algorithms.common import queue_one_at_a_time
from qsched.algorithms.estimators import (
    estimated_fidelity,
    fits,
    processing_time,
    representative_circuit,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic


class _CycleProblem(Problem):
    """Eq. (1) over integer QPU vectors, with the capacity constraint."""

    def __init__(
        self, exec_time: np.ndarray, error: np.ndarray, qubits: np.ndarray, capacity: np.ndarray, waiting: np.ndarray
    ) -> None:
        num_jobs, num_qpus = exec_time.shape
        super().__init__(n_var=num_jobs, n_obj=2, n_ieq_constr=1, xl=0, xu=num_qpus - 1, vtype=int)
        self.exec_time, self.error = exec_time, error
        self.qubits, self.capacity, self.waiting = qubits, capacity, waiting
        self.num_qpus = num_qpus

    def objectives(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=int)
        jobs = np.arange(X.shape[1])
        rows = np.repeat(np.arange(X.shape[0]), X.shape[1])
        load = np.zeros((X.shape[0], self.num_qpus))
        np.add.at(load, (rows, X.ravel()), self.exec_time[jobs, X].ravel())
        completion = self.waiting[X] + np.take_along_axis(load, X, axis=1)
        return np.column_stack([completion.mean(axis=1), self.error[jobs, X].mean(axis=1)])

    def _evaluate(self, X: np.ndarray, out: dict[str, np.ndarray], *args: object, **kwargs: object) -> None:
        X = np.asarray(X, dtype=int)
        out["F"] = self.objectives(X)
        out["G"] = np.maximum(self.qubits[None, :] - self.capacity[X], 0).sum(axis=1, keepdims=True).astype(float)


def pseudo_weight_choice(F: np.ndarray, preference: Sequence[float]) -> int:
    """Eq. (2) pseudo-weights over the front; index closest (L1) to the preference."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    ideal, nadir = F.min(axis=0), F.max(axis=0)
    span = nadir - ideal
    weights = np.where(span > 0, (nadir - F) / np.where(span > 0, span, 1.0), 1.0)
    weights = weights / weights.sum(axis=1, keepdims=True)
    return int(np.argmin(np.abs(weights - np.asarray(preference, dtype=float)).sum(axis=1)))


@register_algorithm("Qonductor")
class Qonductor:
    """NSGA-II fidelity/JCT trade-off with pseudo-weight selection (arXiv:2408.04312)."""

    def __init__(
        self,
        preference: Sequence[float] = (0.5, 0.5),
        pop_size: int = 100,
        max_generations: int = 1000,
        eta: float = 3.0,
        cycle_size: int = 100,
        seed: int = 0,
    ):
        weights = tuple(float(p) for p in preference)
        if len(weights) != 2 or min(weights) < 0 or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError(f"preference must be (p_JCT, p_error) >= 0 summing to 1, got {weights}.")
        if cycle_size < 1:
            raise ValueError(f"cycle_size must be >= 1, got {cycle_size}.")
        self.preference = weights
        self.pop_size = int(pop_size)
        self.max_generations = int(max_generations)
        self.eta = float(eta)
        self.cycle_size = int(cycle_size)
        self.seed = int(seed)
        self.cycles: list[dict] = []

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Run NSGA-II per cycle of jobs and pick one schedule by pseudo-weights."""
        if not scheduler_job:
            return scheduler_job

        qpus = list(machines)
        capacity = np.array([machines[q].capacity for q in qpus])
        order = sorted(
            scheduler_job,
            key=lambda n: (scheduler_job[n].job_info.arrival_time or 0.0, list(scheduler_job).index(n)),
        )
        waiting = np.zeros(len(qpus))
        assignment: dict[str, str] = {}
        self.cycles = []
        for start in range(0, len(order), self.cycle_size):
            names = order[start:start + self.cycle_size]
            exec_time, error = self._estimates(scheduler_job, machines, names, qpus)
            qubits = np.array([representative_circuit(scheduler_job[n].job_info).num_qubits for n in names])
            problem = _CycleProblem(exec_time, error, qubits, capacity, waiting.copy())
            x, front = self._optimise(problem)
            for name, q in zip(names, x, strict=True):
                assignment[name] = qpus[int(q)]
                waiting[int(q)] += exec_time[names.index(name), int(q)]
            self.cycles.append({
                "jobs": len(names),
                "objectives": problem.objectives(x[None, :])[0].tolist(),
                "pareto_size": len(front),
            })

        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job

    @staticmethod
    def _estimates(
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
        names: Sequence[str],
        qpus: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """t (seconds) and 1 - f per job and QPU; t is 0 where the job does not fit (C3 forbids it)."""
        exec_time = np.zeros((len(names), len(qpus)))
        error = np.ones((len(names), len(qpus)))
        for i, name in enumerate(names):
            info = scheduler_job[name].job_info
            fitting = [j for j, q in enumerate(qpus) if fits(info, machines[q])]
            if not fitting:
                raise ValueError(f"Qonductor: job '{name}' fits no QPU.")
            for j in fitting:
                machine = machines[qpus[j]]
                exec_time[i, j] = processing_time(info, machine)
                error[i, j] = 1.0 - estimated_fidelity(info, machine)  # 0 without calibration
        return exec_time, error

    def _optimise(self, problem: _CycleProblem) -> tuple[np.ndarray, np.ndarray]:
        algorithm = NSGA2(
            pop_size=self.pop_size,
            sampling=IntegerRandomSampling(),
            crossover=SBX(prob=1.0, eta=self.eta, vtype=float, repair=RoundingRepair()),
            mutation=PM(prob=1.0, eta=self.eta, vtype=float, repair=RoundingRepair()),
            eliminate_duplicates=True,
        )
        termination = DefaultMultiObjectiveTermination(n_max_gen=self.max_generations)
        result = minimize(problem, algorithm, termination, seed=self.seed, verbose=False)
        if result.X is None:
            raise RuntimeError("Qonductor: NSGA-II found no schedule within QPU capacities.")
        X = np.atleast_2d(np.asarray(result.X, dtype=int))
        F = np.atleast_2d(np.asarray(result.F, dtype=float))
        return X[pseudo_weight_choice(F, self.preference)], X
