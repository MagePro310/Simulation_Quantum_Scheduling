"""MILQ: time-indexed MILP scheduling on a heterogeneous QPU cluster.

After Seitz, Geiger & Mendl, "Multithreaded parallelism for heterogeneous clusters of
QPUs" (arXiv:2311.17490), and the authors' prototype (github.com/qc-tum/milq, MIT,
`src/scheduling/setup_lp.py`). Jobs are unrelated parallel machine jobs with qubit
sizes: each job takes one machine and a contiguous run of integer timesteps, and the
jobs active on a machine at one timestep must fit its qubits, so several jobs can share
a QPU. The objective is the makespan.

Model (the prototype's base LP plus its "simple" model; numbers as in its comments):
    min c_max
    (1)  c_j <= c_max
    (3)  sum_m x_jm = 1
    (11) sum_{m,t} z_jmt = c_j - b_j + 1
    (12) sum_t z_jmt <= T x_jm
    (13) t * sum_m z_jmt <= c_j
    (14) b_j <= t * sum_m z_jmt + T (1 - sum_m z_jmt)
    (15) sum_j q_j z_jmt <= Q_m
    simple: c_j >= b_j + sum_m x_jm (p_jm + s_jm)

Choices where the paper leaves a value open, or where this environment differs:
- p_jm is the engine's own time for the job alone on machine m: shots x (transpiled
  duration per shot + rep_delay), per QPD subexperiment (`estimators.processing_time`).
  The prototype transpiles each job for each backend too; the paper's experiments use
  random times instead.
- Setup times s_jm are 0: the simulator has no reconfiguration cost, and the prototype's
  own `compute_setup_time` returns 0 as well (apart from a placeholder for the first
  job). With s = 0 the paper's "extended" model has the same optimum as the simple one
  (its sequence terms are all setup times), so only the simple model is implemented.
- Time is discretised into T timesteps. By (11) a job spans c_j - b_j + 1 timesteps,
  so a job of k timesteps gets p_jm = k - 1. The step length is chosen so that a greedy
  serial schedule fits in T steps, which keeps the MILP feasible; T is raised to twice
  the jobs on one machine if that is larger. The default T = 16 is coarser than the
  prototype's 2**7 (its experiments use 2**6): with HiGHS, T = 128 ends at the time
  limit barely better than the serial start (gap 0.3-0.8 for 5-64 jobs), while T = 16
  is often solved to optimality and gives shorter makespans. Set it per run with
  scheduling.algorithm_params.MILQ.timesteps.
- Pairs (j, m) where job j does not fit machine m are fixed to 0 instead of being
  excluded by (15) alone. This does not change the feasible set.
- Solver: HiGHS (highspy) with a time limit, instead of Gurobi, started from the greedy
  serial schedule above as its first incumbent. The time-indexed model is hard for
  HiGHS: without a start it often finds no feasible point in minutes even for 5 jobs
  at T = 128, where Gurobi finds one at once. The start only gives the solver an
  incumbent; the model and its optimum are unchanged. The best schedule found within
  the time limit is used, so MILQ is never worse than that serial schedule.
- Cutting is preprocessing in the paper ("only necessary cuts based on the size of the
  QPUs", gate cuts only). Here PreSchedulePhase does it, before MILQ sees the jobs.
- Execution: the engine runs one composite batch per machine at a time. Jobs that the
  MILP starts at the same timestep on a machine form one batch, batches run in start
  order and each waits for the previous one, as the prototype's `_form_bins` does. A job
  the MILP starts while a longer one is still running therefore waits for it.
"""

from __future__ import annotations

from math import ceil

import highspy
import numpy as np
from scipy.sparse import coo_matrix

from source.algorithm.common import merge_dependencies
from source.algorithm.estimators import fits, processing_time, representative_circuit
from source.algorithm.registry import register_algorithm
from source.models.job import JobInfo, SchedulerJobInfo
from source.models.machine import MachineCharacteristic


class _Rows:
    """Sparse constraint rows (CSR) for HiGHS."""

    def __init__(self) -> None:
        self.rows: list[int] = []
        self.cols: list[int] = []
        self.vals: list[float] = []
        self.lower: list[float] = []
        self.upper: list[float] = []

    def add(self, terms: list[tuple[int, float]], lower: float, upper: float) -> None:
        row = len(self.lower)
        for col, val in terms:
            self.rows.append(row)
            self.cols.append(col)
            self.vals.append(val)
        self.lower.append(lower)
        self.upper.append(upper)

    def csr(self, num_vars: int):
        return coo_matrix((self.vals, (self.rows, self.cols)), shape=(len(self.lower), num_vars)).tocsr()


@register_algorithm("MILQ")
class MILQ:
    """Time-indexed MILP minimising makespan (Seitz et al., arXiv:2311.17490)."""

    def __init__(self, timesteps: int = 16, time_limit: float = 300.0, mip_rel_gap: float | None = None):
        if timesteps < 2:
            raise ValueError(f"timesteps must be >= 2, got {timesteps}.")
        self.timesteps = int(timesteps)
        self.time_limit = float(time_limit)
        self.mip_rel_gap = mip_rel_gap
        self.last_solution: dict | None = None
        self.solver_status: dict | None = None

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        if not scheduler_job:
            return scheduler_job

        names = list(scheduler_job)
        machine_names = list(machines)
        seconds = self._processing_times(scheduler_job, machines, names, machine_names)
        steps, step_length, horizon, serial = self._discretise(seconds)
        starts, assigned = self._solve(scheduler_job, machines, names, machine_names, steps, horizon, serial)
        self.last_solution = {
            "step_length": step_length,
            "timesteps": horizon,
            "start": dict(zip(names, starts)),
            "machine": dict(zip(names, assigned)),
            "steps": {name: steps[j][machine_names.index(assigned[j])] for j, name in enumerate(names)},
        }
        self._apply(scheduler_job, names, starts, assigned)
        return scheduler_job

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    @staticmethod
    def _processing_times(scheduler_job, machines, names, machine_names) -> list[list[float | None]]:
        """p_jm in seconds; None where job j does not fit machine m."""
        seconds: list[list[float | None]] = []
        for name in names:
            info = scheduler_job[name].job_information
            row = [
                processing_time(info, machines[m]) if fits(info, machines[m]) else None
                for m in machine_names
            ]
            if all(value is None for value in row):
                width = representative_circuit(info).num_qubits
                raise ValueError(f"MILQ: job '{name}' ({width} qubits) fits no machine.")
            seconds.append(row)
        return seconds

    def _discretise(self, seconds: list[list[float | None]]):
        """Integer timesteps per (job, machine), the step length, the horizon T, and the
        greedy serial schedule (machine index per job, jobs in order per machine).

        The step length makes that schedule (longest job first, onto the machine where it
        finishes earliest, one job at a time) fit within T steps even after rounding up.
        """
        num_machines = len(seconds[0])
        load = [0.0] * num_machines
        count = [0] * num_machines
        serial: list[list[int]] = [[] for _ in range(num_machines)]
        order = sorted(range(len(seconds)), key=lambda j: -min(v for v in seconds[j] if v is not None))
        for j in order:
            m = min(
                (m for m in range(num_machines) if seconds[j][m] is not None),
                key=lambda m: load[m] + seconds[j][m],
            )
            load[m] += seconds[j][m]
            count[m] += 1
            serial[m].append(j)

        busiest = max(count)
        horizon = max(self.timesteps, 2 * busiest)
        step_length = max(load) / (horizon - busiest)
        steps = [
            [None if value is None else max(1, ceil(value / step_length - 1e-9)) for value in row]
            for row in seconds
        ]
        return steps, step_length, horizon, serial

    # ------------------------------------------------------------------
    # MILP
    # ------------------------------------------------------------------

    def _solve(self, scheduler_job, machines, names, machine_names, steps, horizon, serial):
        num_jobs, num_machines, T = len(names), len(machine_names), horizon
        qubits = [representative_circuit(scheduler_job[n].job_information).num_qubits for n in names]
        capacity = [machines[m].capacity for m in machine_names]

        def x(j, m):
            return j * num_machines + m

        z0 = num_jobs * num_machines

        def z(j, m, t):
            return z0 + (j * num_machines + m) * T + t

        c0 = z0 + num_jobs * num_machines * T
        b0 = c0 + num_jobs
        cmax = b0 + num_jobs
        num_vars = cmax + 1

        lower = np.zeros(num_vars)
        upper = np.ones(num_vars)
        upper[c0:cmax] = T - 1
        upper[cmax] = T
        integrality = np.zeros(num_vars)
        integrality[:c0] = 1
        for j in range(num_jobs):
            for m in range(num_machines):
                if steps[j][m] is None:
                    upper[x(j, m)] = 0
                    upper[z(j, m, 0):z(j, m, 0) + T] = 0

        rows = _Rows()
        for j in range(num_jobs):
            fitting = [m for m in range(num_machines) if steps[j][m] is not None]
            rows.add([(c0 + j, 1.0), (cmax, -1.0)], -np.inf, 0.0)  # (1)
            rows.add([(x(j, m), 1.0) for m in fitting], 1.0, 1.0)  # (3)
            rows.add(  # (11)
                [(z(j, m, t), 1.0) for m in fitting for t in range(T)] + [(c0 + j, -1.0), (b0 + j, 1.0)],
                1.0, 1.0,
            )
            for m in fitting:  # (12)
                rows.add([(z(j, m, t), 1.0) for t in range(T)] + [(x(j, m), -float(T))], -np.inf, 0.0)
            for t in range(1, T):  # (13); t = 0 holds trivially
                rows.add([(z(j, m, t), float(t)) for m in fitting] + [(c0 + j, -1.0)], -np.inf, 0.0)
            for t in range(T):  # (14) rearranged: b_j + sum_m (T - t) z_jmt <= T
                rows.add([(z(j, m, t), float(T - t)) for m in fitting] + [(b0 + j, 1.0)], -np.inf, float(T))
            # simple model: c_j - b_j - sum_m (k_jm - 1) x_jm >= 0, setup times 0
            rows.add(
                [(c0 + j, 1.0), (b0 + j, -1.0)] + [(x(j, m), -float(steps[j][m] - 1)) for m in fitting],
                0.0, np.inf,
            )
        for m in range(num_machines):  # (15)
            members = [j for j in range(num_jobs) if steps[j][m] is not None]
            for t in range(T):
                rows.add([(z(j, m, t), float(qubits[j])) for j in members], -np.inf, float(capacity[m]))

        # Warm start: the greedy serial schedule, one job at a time per machine
        start = np.zeros(num_vars)
        for m, order in enumerate(serial):
            t0 = 0
            for j in order:
                k = steps[j][m]
                start[x(j, m)] = 1.0
                start[z(j, m, t0):z(j, m, t0) + k] = 1.0
                start[b0 + j] = t0
                start[c0 + j] = t0 + k - 1
                t0 += k
        start[cmax] = max(start[c0:b0])

        solution = self._run_highs(rows, num_vars, lower, upper, integrality, cmax, start)
        starts: list[int] = []
        assigned: list[str] = []
        for j in range(num_jobs):
            m = max(range(num_machines), key=lambda m: solution[x(j, m)])
            active = [t for t in range(T) if solution[z(j, m, t)] > 0.5]
            starts.append(min(active))
            assigned.append(machine_names[m])
        return starts, assigned

    def _run_highs(self, rows: _Rows, num_vars, lower, upper, integrality, objective_col, start) -> np.ndarray:
        """Minimise the objective column with HiGHS from a feasible start; best solution found."""
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        highs.setOptionValue("time_limit", self.time_limit)
        highs.setOptionValue("random_seed", 0)
        highs.setOptionValue("threads", 1)
        if self.mip_rel_gap is not None:
            highs.setOptionValue("mip_rel_gap", float(self.mip_rel_gap))
        highs.addVars(num_vars, lower, upper)
        integer = np.flatnonzero(integrality).astype(np.int32)
        highs.changeColsIntegrality(len(integer), integer, np.ones(len(integer), dtype=np.uint8))
        highs.changeColsCost(1, np.array([objective_col], dtype=np.int32), np.array([1.0]))
        matrix = rows.csr(num_vars)
        highs.addRows(
            matrix.shape[0], np.array(rows.lower), np.array(rows.upper), matrix.nnz,
            matrix.indptr[:-1].astype(np.int32), matrix.indices.astype(np.int32), matrix.data,
        )
        initial = highspy.HighsSolution()
        initial.col_value = list(start)
        highs.setSolution(initial)
        highs.run()
        solution = highs.getSolution()
        info = highs.getInfo()
        self.solver_status = {
            "model_status": highs.modelStatusToString(highs.getModelStatus()),
            "objective": float(info.objective_function_value),
            "mip_gap": float(info.mip_gap),
            "used_warm_start_only": not solution.value_valid,
        }
        if not solution.value_valid:
            # The start is feasible by construction; HiGHS returned nothing better
            return start
        return np.array(solution.col_value)

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

    @staticmethod
    def _apply(scheduler_job, names, starts, assigned) -> None:
        """One batch per (machine, start timestep), run in start order behind a barrier."""
        by_machine: dict[str, dict[int, list[str]]] = {}
        for name, start, machine in zip(names, starts, assigned):
            by_machine.setdefault(machine, {}).setdefault(start, []).append(name)
        for machine, groups in by_machine.items():
            previous: list[JobInfo] = []
            for order, start in enumerate(sorted(groups)):
                for name in groups[start]:
                    job = scheduler_job[name]
                    job.assigned_machine = machine
                    job.dispatch_order = order
                    job.depends_on = merge_dependencies(job.depends_on or [], previous)
                previous = [scheduler_job[name].job_information for name in groups[start]]
