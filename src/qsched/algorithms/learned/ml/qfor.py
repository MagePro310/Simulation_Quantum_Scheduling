"""QFOR's environment (Nguyen, Usman & Buyya, ACM TQC 2026, arXiv:2508.04974).

Extends the QSimPy placement loop (`placement_env.py`) with calibration-aware rewards:

    F_ij   = prod over gates g of the job compiled for j of (1 - E_j(g))          (3)
    R_rf   = F_ij / F'_ij,  F'_ij = (1 - e1_bar)^g1 (1 - e2_bar)^g2               (4)
    R_cb   = w_d d_i / D_max + w_g (g1_i + g2_i) / G_max                          (5)
    R_rb   = (F_ij - F_worst) / (F_best - F_worst)                                (6)
    F_score = 0.8 R_rf + 0.1 R_cb + 0.1 R_rb                                     (7)
    T_exec = shots x critical-path gate time of the compiled job                  (8)
    reward = F_score - beta T_ij / T_bound when placed, P_fail otherwise          (17)

The state is the task's features and each QNode's, all in [0, 1] (Eq. 14).

Choices where the paper leaves a value open:
- F'_ij: the mean one- and two-qubit gate errors over every QNode of the cluster, raised
  to the gate counts of the job compiled for j (the paper: "expected fidelity from
  average gate errors of all available quantum nodes").
- w_d = w_g = 0.5; D_max = 1e3 layers and G_max = 1e4 gates, the bounds that also
  normalise the task features. F_best and F_worst run over the QNodes the job fits
  (R_rb = 1 when they are equal).
- T_bound = the sum over tasks of their longest execution time, the latest any task
  could complete; P_fail = -1, below every reward of a placement (F_score >= 0,
  beta T / T_bound <= beta <= 1).
- Task features: qubits, depth, one- and two-qubit gate counts, measurements and, as
  "circuit structure", the two-qubit share of the gates. QNode features: queue length,
  next available time (the paper's), qubits, mean one- and two-qubit gate error and
  duration (its QNode tuple, Eq. 2). Padding QNodes are all zeros.

Notation in the code (`QFOREnv.fidelity_score`, `success_reward`):
    F_ij              `d["fidelity"][machine]` (`d` = the task's data, from `QFOR.make_env`)
    F'_ij             `expected`, from `e1_bar`, `e2_bar` and the compiled counts g1, g2
    R_rf, R_cb, R_rb  `relative`, `complexity`, `rank`
    w_d, w_g          `complexity_weights`;  D_max, G_max: `DEPTH_BOUND`, `GATE_BOUND`
    0.8, 0.1, 0.1     `weights` (a1, a2, a3);  F_score: `fidelity_score(task, machine)`
    T_ij              wait + duration in `success_reward`;  T_bound: `time_bound`
    beta, P_fail      `beta`, `p_fail`
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from gymnasium import spaces

from qsched.algorithms.learned.ml.placement_env import PlacementEnv, PlacementTask

QUBIT_BOUND, DEPTH_BOUND, GATE_BOUND = 127.0, 1e3, 1e4
DURATION_1Q_BOUND, DURATION_2Q_BOUND = 1e-6, 1e-5
NODE_FEATURES = 7


class QFOREnv(PlacementEnv):
    """tasks[i].data: qubits, depth, g1, g2, measurements, fidelity (per machine, None if
    no fit), compiled_counts (per machine); nodes: dicts of qubits, e1, e2, d1, d2."""

    def __init__(self, tasks: list[PlacementTask], nodes: list[dict[str, float]], max_machines: int = 6,
                 max_attempts: int = 10, beta: float = 0.5, weights: Sequence[float] = (0.8, 0.1, 0.1),
                 complexity_weights: Sequence[float] = (0.5, 0.5), p_fail: float = -1.0) -> None:
        self.nodes, self.beta, self.weights = nodes, float(beta), tuple(float(w) for w in weights)
        self.complexity_weights, self.p_fail = tuple(float(w) for w in complexity_weights), float(p_fail)
        self.obs_dim = 6 + NODE_FEATURES * max_machines
        self.e1_bar = float(np.mean([n["e1"] for n in nodes])) if nodes else 0.0
        self.e2_bar = float(np.mean([n["e2"] for n in nodes])) if nodes else 0.0
        self.time_bound = max(sum(max(t for t in task.exec_time if t is not None) for task in tasks), 1e-12)
        super().__init__(tasks, len(nodes), max_machines, max_attempts)

    def observation(self, task: int) -> np.ndarray:
        """Task features and every QNode's, in [0, 1] (Eq. 14)."""
        d = self.tasks[task].data
        gates = d["g1"] + d["g2"]
        task_part = [
            d["qubits"] / QUBIT_BOUND, d["depth"] / DEPTH_BOUND, d["g1"] / GATE_BOUND, d["g2"] / GATE_BOUND,
            d["measurements"] / QUBIT_BOUND, d["g2"] / gates if gates else 0.0,
        ]
        node_part = np.zeros((self.max_machines, NODE_FEATURES))
        for m, node in enumerate(self.nodes):
            node_part[m] = [
                self.queued[m] / max(len(self.tasks), 1), self.free_at[m] / self.time_bound, node["qubits"] / QUBIT_BOUND,
                node["e1"], node["e2"], node["d1"] / DURATION_1Q_BOUND, node["d2"] / DURATION_2Q_BOUND,
            ]
        return np.clip(np.concatenate([task_part, node_part.ravel()]), 0.0, 1.0)

    def fidelity_score(self, task: int, machine: int) -> float:
        """F_score of the task on the machine (Eqs. 4-7)."""
        d = self.tasks[task].data
        fidelity = d["fidelity"][machine]
        g1, g2 = d["compiled_counts"][machine]
        expected = (1.0 - self.e1_bar) ** g1 * (1.0 - self.e2_bar) ** g2
        relative = fidelity / expected if expected > 0 else 0.0
        w_d, w_g = self.complexity_weights
        complexity = w_d * min(d["depth"] / DEPTH_BOUND, 1.0) + w_g * min((d["g1"] + d["g2"]) / GATE_BOUND, 1.0)
        feasible = [f for f in d["fidelity"] if f is not None]
        best, worst = max(feasible), min(feasible)
        rank = (fidelity - worst) / (best - worst) if best > worst else 1.0
        a1, a2, a3 = self.weights
        return a1 * relative + a2 * complexity + a3 * rank

    def success_reward(self, task: int, machine: int, wait: float, duration: float) -> float:
        """F_score - beta T / T_bound (Eq. 17)."""
        return self.fidelity_score(task, machine) - self.beta * (wait + duration) / self.time_bound

    def failure_reward(self, task: int) -> float:
        """P_fail, for a QNode that cannot hold the task."""
        return self.p_fail


def workload_env(seed: int, max_machines: int = 6, max_jobs: int | None = None, beta: float = 0.5,
                 max_attempts: int = 10) -> QFOREnv | None:
    """The QFOR episode of training or validation workload `seed` (see `workloads.py`);
    None if the mandatory cut rejected every job."""
    from qsched.algorithms.learned.ml.workloads import draw_workload, workload_summary
    from qsched.algorithms.learned.qfor import QFOR

    config, jobs, machines = draw_workload(seed, max_machines=max_machines, max_jobs=max_jobs)
    if not jobs:
        return None
    env = QFOR(beta=beta, max_attempts=max_attempts).make_env(jobs, machines, max_machines)
    env.workload = workload_summary(seed, config, jobs, machines)
    return env


def load_policy(path: str | Path) -> tuple[Callable[[np.ndarray], int], int]:
    """(deterministic act function, max_machines) of a trained Stable-Baselines3 PPO policy."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"QFOR: no trained policy at '{path}'. Train one with "
            "`python experiments/train/qfor.py` or pass algorithm_params.QFOR.model_path."
        )
    from stable_baselines3 import PPO

    model = PPO.load(path, device="cpu")

    def act(observation: np.ndarray) -> int:
        return int(model.predict(observation, deterministic=True)[0])

    space = model.action_space
    if not isinstance(space, spaces.Discrete):
        raise ValueError(f"QFOR: '{path}' is not a policy over a discrete action space.")
    return act, int(space.n)
