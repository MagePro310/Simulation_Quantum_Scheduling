"""Rainbow DQN learner for DRLQ's network (`drlq.RainbowNetwork`), as RLlib's DQN runs it.

DRLQ (Nguyen et al., IEEE CLOUD 2024) trains with RLlib's DQN. Its Algorithm 1 names
these components: double Q-learning, prioritized replay, n-step returns, distributional
(C51) values and noisy nets. QSimPy's params.json adds a dueling head. This module is that
learner on one environment:

- Replay: proportional prioritized replay (alpha, constant beta, eps added to priorities).
  New transitions get the largest priority seen so far.
- n-step: transitions carry the discounted n-step return, the state n steps later and
  gamma^k. Episodes end early on termination; a truncated episode bootstraps.
- Target: double Q. The online network (with noise) picks a' at s_{t+n}; the target
  network's distribution for a' is shifted by r + gamma^k z, then projected onto the atoms.
- Loss: cross-entropy of the online distribution against that projection, weighted by
  importance-sampling weights. Each sample's loss is its new priority.
- Optimisation: Adam (eps 1e-8), gradients clipped at global norm 40. The target network
  is copied every `target_update` steps (tau 1).
- Exploration: noisy layers, plus RLlib's EpsilonGreedy exploration (1.0 to 0.02 over
  10000 steps), which DRLQ's config keeps alongside noisy = True.

One gradient step of `batch_size` follows every `train_freq` environment steps, once
`learning_starts` steps have been collected.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from qsched.algorithms.learned.ml.drlq import RainbowNetwork

# (observation, action, n-step return, observation n steps later, gamma^n or 0 if terminated)
Transition = tuple[np.ndarray, int, float, np.ndarray, float]


@dataclass
class RainbowConfig:
    """Hyperparameters of the Rainbow learner: replay, n-step returns, exploration, optimisation."""
    lr: float = 0.01
    gamma: float = 0.99
    n_step: int = 3
    batch_size: int = 180
    buffer_size: int = 60_000
    alpha: float = 0.5
    beta: float = 0.5
    priority_eps: float = 3e-6
    target_update: int = 500
    learning_starts: int = 1000
    train_freq: int = 4
    grad_clip: float = 40.0
    adam_eps: float = 1e-8
    epsilon_start: float = 1.0
    epsilon_final: float = 0.02
    epsilon_steps: int = 10_000


class PrioritizedReplay:
    """Proportional prioritized replay over n-step transitions (circular buffer)."""

    def __init__(self, capacity: int, obs_dim: int, alpha: float, eps: float, rng: np.random.Generator):
        self.capacity, self.alpha, self.eps, self.rng = capacity, alpha, eps, rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.discount = np.zeros(capacity, dtype=np.float32)  # gamma^k, 0 when the episode terminated
        self.priority = np.zeros(capacity, dtype=np.float64)
        self.size, self.position, self.max_priority = 0, 0, 1.0

    def add(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, discount: float) -> None:
        """Store a transition with the highest priority seen so far."""
        i = self.position
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.discount[i] = next_obs, discount
        self.priority[i] = self.max_priority
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float) -> tuple[np.ndarray, np.ndarray]:
        """Indices drawn by priority^alpha, with importance-sampling weights for beta."""
        scaled = self.priority[: self.size] ** self.alpha
        probabilities = scaled / scaled.sum()
        index = self.rng.choice(self.size, size=batch_size, p=probabilities)
        weights = (self.size * probabilities[index]) ** (-beta)
        weights /= weights.max()
        return index, weights.astype(np.float32)

    def update(self, index: np.ndarray, priorities: np.ndarray) -> None:
        """Set the priorities of the sampled transitions (their new losses)."""
        priorities = np.asarray(priorities, dtype=np.float64) + self.eps
        self.priority[index] = priorities
        self.max_priority = max(self.max_priority, float(priorities.max()))


class NStepBuffer:
    """Turns one-step transitions into n-step ones."""

    def __init__(self, n: int, gamma: float):
        self.n, self.gamma = n, gamma
        self.pending: deque[tuple[np.ndarray, int, float]] = deque()

    def push(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, terminated: bool, truncated: bool
    ) -> list[Transition]:
        """Add a step; return the n-step transitions now complete."""
        self.pending.append((obs, action, reward))
        ready: list[Transition] = []
        if terminated or truncated:
            while self.pending:  # flush: shorter returns at the episode end
                ready.append(self._emit(next_obs, terminated))
        elif len(self.pending) >= self.n:
            ready.append(self._emit(next_obs, False))
        return ready

    def _emit(self, next_obs: np.ndarray, terminated: bool) -> Transition:
        steps = len(self.pending)
        ret = sum(self.gamma**k * r for k, (_, _, r) in enumerate(self.pending))
        obs, action, _ = self.pending.popleft()
        return obs, action, ret, next_obs, 0.0 if terminated else self.gamma**steps


class RainbowLearner:
    """Trains a RainbowNetwork from one environment's transitions (see module docstring)."""
    def __init__(self, obs_dim: int, num_actions: int, config: RainbowConfig, network_config: dict | None = None,
                 seed: int = 0, device: str = "cpu"):
        torch.manual_seed(seed)
        self.config, self.device = config, torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.online = RainbowNetwork(obs_dim, num_actions, network_config).to(self.device)
        self.target = copy.deepcopy(self.online)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.lr, eps=config.adam_eps)
        self.replay = PrioritizedReplay(config.buffer_size, obs_dim, config.alpha, config.priority_eps, self.rng)
        self.nstep = NStepBuffer(config.n_step, config.gamma)
        self.num_actions, self.steps, self.updates = num_actions, 0, 0
        support = self.online.support
        self.v_min, self.v_max = float(support[0]), float(support[-1])
        self.delta_z = (self.v_max - self.v_min) / (self.online.atoms - 1)

    # ------------------------------------------------------------------ acting

    def epsilon(self) -> float:
        """Exploration rate, decayed linearly from epsilon_start to epsilon_final."""
        c = self.config
        fraction = min(self.steps / max(c.epsilon_steps, 1), 1.0)
        return c.epsilon_start + fraction * (c.epsilon_final - c.epsilon_start)

    def explore(self, observation: np.ndarray) -> int:
        """Training action: epsilon-greedy over the noisy network's expected values."""
        if self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.num_actions))
        self.online.train()
        with torch.no_grad():
            q = self.online.q_values(torch.as_tensor(observation, dtype=torch.float32, device=self.device)[None])
        return int(q.argmax(dim=1))

    def greedy(self, observation: np.ndarray) -> int:
        """Evaluation action: noise off, as the DRLQ algorithm acts."""
        self.online.eval()
        with torch.no_grad():
            q = self.online.q_values(torch.as_tensor(observation, dtype=torch.float32, device=self.device)[None])
        return int(q.argmax(dim=1))

    # ------------------------------------------------------------------ learning

    def observe(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, terminated: bool, truncated: bool
    ) -> float | None:
        """Record one environment step; train when due. Returns the loss of an update, if any."""
        for transition in self.nstep.push(obs, action, reward, next_obs, terminated, truncated):
            self.replay.add(*transition)
        self.steps += 1
        c = self.config
        loss = None
        if self.steps >= c.learning_starts and self.replay.size >= c.batch_size and self.steps % c.train_freq == 0:
            loss = self.update()
        if self.steps % c.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss

    def update(self) -> float:
        """One gradient step on a prioritised batch; returns the loss."""
        c = self.config
        index, weights = self.replay.sample(c.batch_size, c.beta)
        tensor = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype, device=self.device)
        obs, next_obs = tensor(self.replay.obs[index]), tensor(self.replay.next_obs[index])
        actions = tensor(self.replay.action[index], torch.int64)
        rewards, discounts = tensor(self.replay.reward[index]), tensor(self.replay.discount[index])

        self.online.train()
        with torch.no_grad():
            next_action = self.online.q_values(next_obs).argmax(dim=1)  # double Q: online picks
            next_dist = self.target(next_obs).exp()[torch.arange(len(index)), next_action]  # target evaluates
            target = self._project(next_dist, rewards, discounts)

        log_p = self.online(obs)[torch.arange(len(index)), actions]
        per_sample = -(target * log_p).sum(dim=1)
        loss = (tensor(weights) * per_sample).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), c.grad_clip)
        self.optimizer.step()
        self.replay.update(index, per_sample.detach().cpu().numpy())
        self.updates += 1
        return loss.item()

    def _project(self, next_dist: torch.Tensor, rewards: torch.Tensor, discounts: torch.Tensor) -> torch.Tensor:
        """C51 projection of r + discount * z onto the fixed atoms."""
        support = self.online.support
        tz = (rewards[:, None] + discounts[:, None] * support[None]).clamp(self.v_min, self.v_max)
        b = (tz - self.v_min) / self.delta_z
        lower, upper = b.floor().long(), b.ceil().long()
        # an exact hit on an atom (lower == upper) keeps its whole mass there
        lower[(upper > 0) & (lower == upper)] -= 1
        upper[(lower < self.online.atoms - 1) & (lower == upper)] += 1
        projected = torch.zeros_like(next_dist)
        projected.scatter_add_(1, lower, next_dist * (upper.float() - b))
        projected.scatter_add_(1, upper, next_dist * (b - lower.float()))
        return projected
