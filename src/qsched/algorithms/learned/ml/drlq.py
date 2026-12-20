"""DRLQ's environment and Rainbow network (Nguyen, Usman & Buyya, IEEE CLOUD 2024).

Environment (QSimPy's gym env, github.com/Cloudslab/qsimpy, gymenv_qsimpy.py; GPL-3,
reimplemented, not copied):
    observation  [arrival time, qubits, circuit layers, rescheduling count]
                 + per QNode [qubits, D1CPS, next available time]           (Eqs. 7-9)
                 rescaled from [0, bound] to [-1, 1] (QSimPy's rescale_-1_1; see below)
    action       QNode index                                                (Eqs. 10-11)
    t_exec       layers x shots / D1CPS                                     (Eq. 2)
    reward       (1 / t) (1 - alpha kappa) when placed, t = wait + exec,
                 Delta (1 + alpha kappa) when the QNode cannot hold it      (Eq. 12)
                 Delta = -10, alpha = 0.1 (the paper's tuned values)
Bounds fit this benchmark, not QSimPy's (qubits 500, layers 1e6, time 1e7 s, rescheduling
1e3), which were set for QNodes of 127 qubits. On 5-7 qubit machines those bounds left
every feature within 0.03 of -1: the network could not tell a 2-qubit task from a
7-qubit one, and the 4-machine policy sent every task to the one 7-qubit machine,
the only choice never penalised. Here qubits are bounded by 10 (the widest circuit of
the experiment matrix), the rescheduling count by `max_attempts`, D1CPS keeps 1e4.
Layers (median 8, up to ~320 on the training workloads) and times (a QNode's queue
reaches ~3000 s) are heavy-tailed, so they are rescaled on a log scale,
log(1 + x) / log(1 + bound), with bounds 1e3 layers and 1e4 s.

Network (the paper's Rainbow, with the RLlib DQN configuration QSimPy ships,
results/DQN_qce_1000/*/params.json): MLP trunk (256, 256) tanh; dueling value and
advantage heads of one 256 ReLU layer, noisy (factorised Gaussian, sigma0 = 0.5);
distributional C51 over 10 atoms in [-10, 10] (the paper's tuned values). At inference
the noise is off and the greedy action maximises the expected value of the atoms.

Notation in the code (`DRLQEnv`; the placement loop is `placement_env.PlacementEnv`):
    task, QNode     `tasks[i]` (`PlacementTask`), machine index into `nodes` = (qubits, d1cps)
    kappa           `attempts[task]`: reschedulings so far
    t_exec          `tasks[i].exec_time[m]` (built by `DRLQ.make_env`: layers x shots / D1CPS)
    wait            the QNode's `free_at[m]` when the task is placed
    Delta, alpha    `delta`, `alpha`;  Eq. 12: `success_reward`, `failure_reward`
    bounds          `QUBIT_BOUND`, `LAYER_BOUND`, `TIME_BOUND`, `D1CPS_BOUND`
                    (`_rescale` and `_rescale_log` map [0, bound] to [-1, 1])
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from qsched.algorithms.learned.ml.placement_env import PlacementEnv, PlacementTask

QUBIT_BOUND = 10.0  # widest circuit of the experiment matrix (machines have 5-7 qubits)
LAYER_BOUND = 1e3  # log scale
TIME_BOUND = 1e4  # seconds, log scale: arrival time and a QNode's next available time
D1CPS_BOUND = 1e4
DEFAULT_NETWORK = {"atoms": 10, "v_min": -10.0, "v_max": 10.0, "hiddens": [256, 256], "head": 256, "sigma0": 0.5}


def _rescale(value: float, bound: float) -> float:
    """[0, bound] -> [-1, 1], linearly (values outside are clipped)."""
    return 2.0 * min(max(float(value), 0.0), bound) / bound - 1.0


def _rescale_log(value: float, bound: float) -> float:
    """[0, bound] -> [-1, 1] on log(1 + x), for heavy-tailed features (clipped)."""
    return 2.0 * math.log1p(min(max(float(value), 0.0), bound)) / math.log1p(bound) - 1.0


class DRLQEnv(PlacementEnv):
    """tasks[i].data: qubits, layers; nodes: (qubits, d1cps) per machine of the cluster."""

    def __init__(self, tasks: list[PlacementTask], nodes: list[tuple[int, float]], max_machines: int = 6,
                 max_attempts: int = 10, delta: float = -10.0, alpha: float = 0.1):
        self.nodes, self.delta, self.alpha = nodes, float(delta), float(alpha)
        self.obs_dim = 4 + 3 * max_machines
        super().__init__(tasks, len(nodes), max_machines, max_attempts)

    def observation(self, task: int) -> np.ndarray:
        """Task features and every QNode's, rescaled to [-1, 1] (Eqs. 7-9)."""
        info = self.tasks[task].data
        task_part = [
            _rescale_log(0.0, TIME_BOUND),  # arrival time: the whole batch arrives at t = 0
            _rescale(info["qubits"], QUBIT_BOUND),
            _rescale_log(info["layers"], LAYER_BOUND),
            _rescale(self.attempts[task], max(self.max_attempts, 1)),
        ]
        node_part = np.full((self.max_machines, 3), -1.0)
        for m, (qubits, d1cps) in enumerate(self.nodes):
            node_part[m] = [
                _rescale(qubits, QUBIT_BOUND),
                _rescale(d1cps, D1CPS_BOUND),
                _rescale_log(self.free_at[m], TIME_BOUND),
            ]
        return np.concatenate([task_part, node_part.ravel()])

    def success_reward(self, task: int, machine: int, wait: float, duration: float) -> float:
        """(1 / t) (1 - alpha kappa), t = wait + execution (Eq. 12)."""
        return (1.0 / max(wait + duration, 1e-9)) * (1.0 - self.alpha * self.attempts[task])

    def failure_reward(self, task: int) -> float:
        """Delta (1 + alpha kappa) for a QNode that cannot hold the task (Eq. 12)."""
        return self.delta * (1.0 + self.alpha * self.attempts[task])


class NoisyLinear(nn.Module):
    """Factorised Gaussian noisy layer (Fortunato et al.); deterministic in eval mode."""

    def __init__(self, in_features: int, out_features: int, sigma0: float = 0.5):
        super().__init__()
        bound = 1.0 / math.sqrt(in_features)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features).uniform_(-bound, bound))
        self.bias_mu = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
        self.weight_sigma = nn.Parameter(torch.full((out_features, in_features), sigma0 * bound))
        self.bias_sigma = nn.Parameter(torch.full((out_features,), sigma0 * bound))

    def _noise(self, size: int) -> torch.Tensor:
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign() * x.abs().sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Linear layer whose weights get factorised Gaussian noise while training."""
        if not self.training:
            return functional.linear(x, self.weight_mu, self.bias_mu)
        eps_in, eps_out = self._noise(self.weight_mu.shape[1]), self._noise(self.weight_mu.shape[0])
        weight = self.weight_mu + self.weight_sigma * torch.outer(eps_out, eps_in)
        return functional.linear(x, weight, self.bias_mu + self.bias_sigma * eps_out)


class RainbowNetwork(nn.Module):
    """Dueling, noisy, distributional Q-network; forward returns log-probabilities (B, A, atoms)."""

    support: torch.Tensor  # the value atoms z_i, a registered buffer

    def __init__(self, obs_dim: int, num_actions: int, config: dict[str, Any] | None = None):
        super().__init__()
        c = {**DEFAULT_NETWORK, **(config or {})}
        self.config, self.num_actions, self.atoms = c, num_actions, int(c["atoms"])
        layers, width = [], obs_dim
        for hidden in c["hiddens"]:
            layers += [nn.Linear(width, int(hidden)), nn.Tanh()]
            width = int(hidden)
        self.trunk = nn.Sequential(*layers)
        head, sigma0 = int(c["head"]), float(c["sigma0"])
        self.advantage = nn.Sequential(NoisyLinear(width, head, sigma0), nn.ReLU(), NoisyLinear(head, num_actions * self.atoms, sigma0))
        self.value = nn.Sequential(NoisyLinear(width, head, sigma0), nn.ReLU(), NoisyLinear(head, self.atoms, sigma0))
        self.register_buffer("support", torch.linspace(float(c["v_min"]), float(c["v_max"]), self.atoms))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Log-probabilities over the value atoms, per action."""
        h = self.trunk(obs)
        advantage = self.advantage(h).view(-1, self.num_actions, self.atoms)
        value = self.value(h).view(-1, 1, self.atoms)
        return functional.log_softmax(value + advantage - advantage.mean(dim=1, keepdim=True), dim=-1)

    def q_values(self, obs: torch.Tensor) -> torch.Tensor:
        """Expected value of each action: the atom values weighted by their probabilities."""
        return (self(obs).exp() * self.support).sum(dim=-1)


def cluster_sizes() -> list[int]:
    """Machine counts of the training clusters: one network is trained per size."""
    from qsched.algorithms.learned.ml.workloads import load_training_workloads

    return sorted({len(machines) for machines in load_training_workloads()["machine_sets"].values()})


def workload_env(seed: int, num_machines: int, max_jobs: int | None = None, max_attempts: int = 10,
                 delta: float = -10.0, alpha: float = 0.1) -> DRLQEnv | None:
    """The DRLQ episode of training or validation workload `seed` (see `workloads.py`) on a
    cluster of exactly `num_machines` machines; None if the mandatory cut rejected every job."""
    from qsched.algorithms.learned.drlq import DRLQ
    from qsched.algorithms.learned.ml.workloads import draw_workload, workload_summary

    config, jobs, machines = draw_workload(seed, max_jobs=max_jobs, num_machines=num_machines)
    if not jobs:
        return None
    env = DRLQ(max_attempts=max_attempts, delta=delta, alpha=alpha).make_env(jobs, machines, num_machines)
    env.workload = workload_summary(seed, config, jobs, machines)
    return env


def save_checkpoint(path: str | Path, network: RainbowNetwork, max_machines: int, extra: dict | None = None) -> None:
    """Save the network's weights with what `load_policy` needs to rebuild it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "obs_dim": network.trunk[0].in_features, "num_actions": network.num_actions, "max_machines": max_machines,
        "config": network.config, "state_dict": network.state_dict(), **(extra or {}),
    }, path)


def load_policy(path: str | Path) -> tuple[Callable[[np.ndarray], int], int]:
    """(greedy act function, max_machines) of a trained checkpoint."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"DRLQ: no trained network at '{path}'. Train one with "
            "`python experiments/train/drlq.py` (`--machines N` for one cluster size) "
            "or pass algorithm_params.DRLQ.model_path."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    network = RainbowNetwork(checkpoint["obs_dim"], checkpoint["num_actions"], checkpoint["config"])
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()

    def act(observation: np.ndarray) -> int:
        with torch.no_grad():
            return int(network.q_values(torch.as_tensor(observation, dtype=torch.float32)[None]).argmax(dim=1))

    return act, int(checkpoint["max_machines"])
