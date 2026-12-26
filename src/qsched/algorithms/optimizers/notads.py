"""NoTaDS: noise- and time-aware ILP placement of cut subcircuits.

After Bhoumik, Majumdar, Saha & Sur-Kolay, "NoTaDS: Distributed Scheduling of Quantum
Circuits with Noise and Time Optimization" (arXiv:2309.06005v3; code
github.com/debasmita2102/NoTODS, file NoTODS.py). Every circuit is cut (Sec. 4: "we
resort to cutting all the circuits, irrespective of whether these can be executed on a
single hardware"), then an ILP places each subcircuit on one device (Sec. 4.3):

    X_ij in {0, 1}                     subcircuit i on device j in H_i (devices it fits)
    (1) sum_j X_ij = 1                 every subcircuit placed once
    (2) sum_i eta_i t_i X_ij <= tau_j  each device's total run time within its bound
    (3) min sum_ij X_ij Q_ij A_i       area-weighted noise score

eta_i is the number of circuit instances subcircuit i runs, t_i its run time, Q_ij the
noise score of i on j (lower is better; mapomatic's score in the paper), A_i in (0, 1]
its area (qubits x two-qubit depth) normalised over all subcircuits. A device runs its
subcircuits one after another (tau_max is defined as sequential execution on one
device), devices run in parallel, and a subcircuit is never split across devices.

Choices where the paper leaves a value open or assumes a setting this benchmark lacks:
- tau. The paper fixes tau_j = tau_min = max_i eta_i t_i for every device and always uses
  more devices than subcircuits, so each device takes about one subcircuit. A batch here
  has more jobs than machines, where tau_min is infeasible. The common bound is the
  tightest feasible one: a first ILP minimises tau subject to (1) and (2) (the same
  constraints, tau as a variable), then the paper's ILP runs with tau_j = tau* (1 +
  tau_slack), tau_slack = 0 by default. With as many devices as subcircuits this gives
  tau* = tau_min, the paper's setting. `tau` (in the units of t) fixes it instead.
- t_i. The paper's model (Sec. 4.2): the circuit's levels (layers of gates run in
  parallel) cost t_2 = 10 if a level holds a two-qubit gate, else t_1 = 1; measurements
  and barriers are not gates. Computed on the subcircuit before compilation, so it is
  the same on every device, as in the paper's constraint. (The code uses
  10 x two-qubit depth + 1 x one-qubit depth instead.)
- eta_i: the subexperiments a cut subcircuit runs (6^k for k cut CNOTs); 1 for a whole
  job.
- l_ij, Q_ij: mapomatic gives the least noisy layout l_ij of i on j, "the initial layout for
  the placement of i on j", and its score, 1 - product of (1 - error) over gates and
  measurements. `placement.best_placement` searches the same layouts; the engine compiles
  the job with l_ij, and Q_ij is the score of the job compiled that way (mapomatic scores it
  before that last compilation). `qubit_placement=False` leaves the layout to the compiler,
  to measure what choosing it is worth.
- A_i: as in the paper's Eq. 3; the code weights by eta_i instead. A subcircuit without
  two-qubit gates gets depth 1, so that 0 < A_i.
- Cut type: the paper and its code cut wires (Circuit-knitting-toolbox's
  cut_circuit_wires); this benchmark has one cutting procedure for every algorithm,
  gate cutting (QPD with local operations, `cut_placement.plan_cut`), so NoTaDS uses it
  too. eta_i is then 6^k for k cut CNOTs instead of the wire-cut instance count.
- Cutting: every eligible root circuit is cut into two halves ([ceil(n/2), floor(n/2)],
  the code's two subcircuits) within the benchmark's cut budget
  (`scheduling.max_subexperiments`); a circuit whose cut exceeds it, or a 1-qubit one,
  is placed whole. Subcircuits PreSchedule made are not cut again. `cut=False` places
  every job whole (the paper says the scheduler "can also be used without circuit
  cutting").
- Solver: HiGHS via scipy.optimize.milp (the paper uses CPLEX), `time_limit` seconds per
  ILP. If the first ILP finds no solution in time, tau* comes from LPT on the t units.
- Order on a device: arrival, then input order (the paper gives none).

Notation in the code (`execute`; note the device index is `k`, the paper's j):
    i, j           job index into `names`, device index `k` into `machine_names`
    H_i            the pairs (i, k) of `pairs`: devices job i fits
    X_ij           `chosen[p]` for pair p = (i, k), from `_place`
    eta_i, t_i     `eta[i]`, `t[i]` (`level_time` with `t1`, `t2`);  eta_i t_i = `weight[i]`
    tau_j          `tau` (one bound for every device); tau* from `_min_tau`, then `tau_slack`
    l_ij, Q_ij     `placements[p]` (its `layout`), `score[p]`;  A_i: `areas[i]` (`area`, normalised)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import Bounds, LinearConstraint, milp

from qsched.algorithms.common import arrival_order, queue_one_at_a_time
from qsched.algorithms.estimators import estimated_fidelity, fits, representative_circuit
from qsched.algorithms.placement import Device, best_placement
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper
from qsched.utils.circuits import NON_GATES
from qsched.utils.timing import num_circuit_runs


def level_time(circuit: QuantumCircuit, t1: float = 1.0, t2: float = 10.0) -> float:
    """Sec. 4.2: sum over the circuit's levels of t2 if the level has a two-qubit gate, else t1."""
    from qiskit.converters import circuit_to_dag

    total = 0.0
    for layer in circuit_to_dag(circuit).layers():
        gates = [node for node in layer["graph"].op_nodes() if node.op.name not in NON_GATES]
        if gates:
            total += t2 if any(len(node.qargs) >= 2 for node in gates) else t1
    return total


def area(circuit: QuantumCircuit) -> float:
    """Qubits x two-qubit depth (at least 1)."""
    depth = circuit.depth(filter_function=lambda instruction: instruction.operation.num_qubits >= 2
                          and instruction.operation.name not in NON_GATES)
    return float(circuit.num_qubits * max(depth, 1))


@register_algorithm("NoTaDS")
class NoTaDS:
    """Cut every circuit, then place subcircuits by an ILP on noise score under a per-device time bound."""

    def __init__(
        self,
        cut: bool = True,
        tau: float | None = None,
        tau_slack: float = 0.0,
        t1: float = 1.0,
        t2: float = 10.0,
        time_limit: float = 60.0,
        qubit_placement: bool = True,
    ):
        if tau is not None and tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}.")
        if tau_slack < 0:
            raise ValueError(f"tau_slack must be >= 0, got {tau_slack}.")
        if t1 <= 0 or t2 <= 0:
            raise ValueError("t1 and t2 must be positive.")
        self.cut = bool(cut)
        self.tau = tau
        self.tau_slack = float(tau_slack)
        self.t1, self.t2 = float(t1), float(t2)
        self.time_limit = float(time_limit)
        self.qubit_placement = bool(qubit_placement)
        self.tau_used: float | None = None
        self.decisions: dict[str, dict] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Cut every eligible job in two, then place every piece by the noise-score ILP."""
        jobs = scheduler_job
        if self.cut:
            jobs = SchedulingCutterHelper.cut_jobs(
                scheduler_job, target_qubits=SchedulingCutterHelper.get_max_capacity(machines), min_qubits=2,
            )

        names = arrival_order(jobs)
        machine_names = list(machines)
        pairs = [(i, k) for i, name in enumerate(names) for k, m in enumerate(machine_names)
                 if fits(jobs[name].job_info, machines[m])]
        placed = {i for i, _ in pairs}
        missing = [names[i] for i in range(len(names)) if i not in placed]
        if missing:
            raise ValueError(f"NoTaDS: {missing} fit no machine (H_i empty).")

        circuits = {name: representative_circuit(jobs[name].job_info) for name in names}
        eta = np.array([num_circuit_runs(jobs[name]) for name in names], dtype=float)
        t = np.array([level_time(circuits[name], self.t1, self.t2) for name in names])
        weight = eta * t
        areas = np.array([area(circuits[name]) for name in names])
        areas = areas / areas.max()
        devices = Device.of(machines) if self.qubit_placement else {}
        placements = {
            (i, k): best_placement(jobs[names[i]].job_info, devices[machine_names[k]])
            for i, k in pairs if machine_names[k] in devices
        }
        score = np.array([
            1.0 - (placements[i, k].fidelity if (i, k) in placements
                   else estimated_fidelity(jobs[names[i]].job_info, machines[machine_names[k]]))
            for i, k in pairs
        ])

        if self.tau is not None:
            tau = self.tau
        else:
            tau = self._min_tau(pairs, weight, len(names), len(machine_names)) * (1 + self.tau_slack)
        self.tau_used = tau
        chosen = self._place(pairs, weight, score * areas[[i for i, _ in pairs]], len(names),
                             len(machine_names), tau)

        assignment = {}
        self.decisions = {}
        for (i, k), value, q in zip(pairs, chosen, score, strict=True):
            if value > 0.5:
                assignment[names[i]] = machine_names[k]
                if (i, k) in placements:
                    jobs[names[i]].initial_layout = placements[i, k].layout
                self.decisions[names[i]] = {"machine": machine_names[k], "score": float(q),
                                            "eta": float(eta[i]), "t": float(t[i]), "area": float(areas[i])}
        queue_one_at_a_time(jobs, {name: assignment[name] for name in names})
        return jobs

    @staticmethod
    def _assignment_rows(
        pairs: Sequence[tuple[int, int]], n_jobs: int, n_machines: int, weight: np.ndarray, extra: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Constraint rows of (1) and (2) over the pair variables, plus `extra` trailing columns."""
        size = len(pairs) + extra
        one = np.zeros((n_jobs, size))
        load = np.zeros((n_machines, size))
        for column, (i, k) in enumerate(pairs):
            one[i, column] = 1.0
            load[k, column] = weight[i]
        return one, load

    def _min_tau(self, pairs: Sequence[tuple[int, int]], weight: np.ndarray, n_jobs: int, n_machines: int) -> float:
        """Smallest common bound tau for which (1) and (2) are feasible."""
        one, load = self._assignment_rows(pairs, n_jobs, n_machines, weight, extra=1)
        load[:, -1] = -1.0
        objective = np.zeros(len(pairs) + 1)
        objective[-1] = 1.0
        integrality = np.ones(len(pairs) + 1)
        integrality[-1] = 0
        upper = np.ones(len(pairs) + 1)
        upper[-1] = np.inf
        fit = milp(objective, integrality=integrality, bounds=Bounds(np.zeros(len(pairs) + 1), upper),
                   constraints=[LinearConstraint(one, 1, 1), LinearConstraint(load, -np.inf, 0)],
                   options={"time_limit": self.time_limit})
        if fit.x is not None:
            return float(np.max(load[:, :-1] @ np.round(fit.x[:-1])))
        return self._lpt_tau(pairs, weight, n_machines)

    @staticmethod
    def _lpt_tau(pairs: Sequence[tuple[int, int]], weight: np.ndarray, n_machines: int) -> float:
        allowed: dict[int, list[int]] = {}
        for i, k in pairs:
            allowed.setdefault(i, []).append(k)
        loads = [0.0] * n_machines
        for i in sorted(allowed, key=lambda i: -weight[i]):
            k = min(allowed[i], key=lambda k: loads[k])
            loads[k] += weight[i]
        return max(loads)

    def _place(
        self, pairs: Sequence[tuple[int, int]], weight: np.ndarray, cost: np.ndarray, n_jobs: int, n_machines: int,
        tau: float,
    ) -> np.ndarray:
        """The paper's ILP (1)-(3) with tau_j = tau on every device."""
        one, load = self._assignment_rows(pairs, n_jobs, n_machines, weight, extra=0)
        bound = tau * (1 + 1e-9) + 1e-9
        fit = milp(cost, integrality=np.ones(len(pairs)), bounds=Bounds(0, 1),
                   constraints=[LinearConstraint(one, 1, 1), LinearConstraint(load, -np.inf, bound)],
                   options={"time_limit": self.time_limit})
        if fit.x is None:
            raise RuntimeError(f"NoTaDS: no placement within tau = {tau:g} ({fit.message}).")
        return np.round(fit.x)
