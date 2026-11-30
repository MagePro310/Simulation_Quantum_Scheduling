"""Task-placement environment shared by DRLQ and QFOR (both built on QSimPy).

The two papers (Nguyen, Usman & Buyya) place one task per step on a QNode: the action
is a QNode index, a QNode runs its tasks one at a time in placement order, and a task
the chosen QNode cannot hold (too few qubits) fails, is counted as a rescheduling
attempt and goes back to the queue. QSimPy (github.com/Cloudslab/qsimpy,
gymenv_qsimpy.py) re-queues it at arrival + 1 s; with the whole batch at t = 0 that is
the back of the queue. The episode ends when every task is placed.

Subclasses define the observation (`observation`), the rewards (`success_reward`,
`failure_reward`) and the per-task estimates they need. `max_machines` fixes the action
space, so one trained policy serves clusters up to that size: an index past the
cluster is an unusable QNode (a failure).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class PlacementTask:
    name: str
    exec_time: list[float | None]  # per machine of the cluster, None where it does not fit
    data: dict[str, Any] = field(default_factory=dict)  # algorithm-specific estimates


class PlacementEnv(gym.Env):
    metadata: dict[str, Any] = {"render_modes": []}
    obs_dim: int = 0

    def __init__(self, tasks: list[PlacementTask], num_machines: int, max_machines: int, max_attempts: int = 10):
        super().__init__()
        if num_machines > max_machines:
            raise ValueError(f"{num_machines} machines exceed the policy's max_machines = {max_machines}.")
        self.tasks, self.num_machines, self.max_machines = tasks, num_machines, max_machines
        self.max_attempts = int(max_attempts)
        self.action_space = spaces.Discrete(max_machines)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.reset()

    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.queue = deque(range(len(self.tasks)))
        self.attempts = [0] * len(self.tasks)
        self.free_at = [0.0] * self.num_machines
        self.queued = [0] * self.num_machines
        self.placements: list[tuple[int, int, float, float]] = []  # (task, machine, wait, exec)
        self.steps = 0
        return self._obs(), {}

    @property
    def current(self) -> int | None:
        return self.queue[0] if self.queue else None

    def valid(self, task: int, machine: int) -> bool:
        return 0 <= machine < self.num_machines and self.tasks[task].exec_time[machine] is not None

    def fallback(self, task: int) -> int:
        """The fitting machine that frees up first (QSimPy's greedy shortest-wait baseline)."""
        fitting = [m for m in range(self.num_machines) if self.valid(task, m)]
        return min(fitting, key=lambda m: (self.free_at[m], m))

    def step(self, action):
        machine = int(action)
        task = self.queue[0]
        if not self.valid(task, machine):
            self.attempts[task] += 1
            self.queue.rotate(-1)
            reward = self.failure_reward(task)
        else:
            wait, duration = self.free_at[machine], self.tasks[task].exec_time[machine]
            self.free_at[machine] += duration
            self.queued[machine] += 1
            self.placements.append((task, machine, wait, duration))
            self.queue.popleft()
            reward = self.success_reward(task, machine, wait, duration)
        self.steps += 1
        terminated = not self.queue
        truncated = not terminated and self.steps >= len(self.tasks) * (self.max_attempts + 1)
        return self._obs(), float(reward), terminated, truncated, {}

    def _obs(self) -> np.ndarray:
        if self.current is None:
            return np.zeros(self.obs_dim, dtype=np.float32)
        return np.asarray(self.observation(self.current), dtype=np.float32)

    # ------------------------------------------------------------------ subclass hooks

    def observation(self, task: int) -> np.ndarray:
        raise NotImplementedError

    def success_reward(self, task: int, machine: int, wait: float, duration: float) -> float:
        raise NotImplementedError

    def failure_reward(self, task: int) -> float:
        raise NotImplementedError


def run_policy(env: PlacementEnv, act: Callable[[np.ndarray], int]) -> list[str]:
    """Place every task with the policy. A task whose next try would exceed max_attempts
    goes to `env.fallback` instead; returns the names of those tasks."""
    observation, _ = env.reset()
    forced = []
    while env.current is not None:
        task = env.current
        action = int(act(observation))
        if not env.valid(task, action) and env.attempts[task] >= env.max_attempts:
            action = env.fallback(task)
            forced.append(env.tasks[task].name)
        observation, *_ = env.step(action)
    return forced
