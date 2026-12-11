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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from qsched.algorithms.common import queue_one_at_a_time
from qsched.core.job import SchedulerJobInfo

# An action as policies give it: an int, a numpy integer, or a 0-d array (stable-baselines3)
Action = int | np.integer | np.ndarray
StepResult = tuple[np.ndarray, float, bool, bool, dict[str, Any]]
# A trained policy as the algorithms use it: (act function, max_machines it was trained for)
Policy = tuple[Callable[[np.ndarray], int], int]


@dataclass
class PlacementTask:
    """One task to place: its name, run time per machine (None if it does not fit) and features."""
    name: str
    exec_time: list[float | None]  # per machine of the cluster, None where it does not fit
    data: dict[str, Any] = field(default_factory=dict)  # algorithm-specific estimates


class PlacementEnv(gym.Env):
    """Gym environment placing one task per step on a QNode; subclasses add rewards and features."""
    metadata: dict[str, Any] = {"render_modes": []}
    obs_dim: int = 0
    workload: dict[str, int | str] | None = None  # which training workload it holds (workloads.py)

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

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode: every task queued, every QNode free at time 0."""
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
        """Index of the task to place next, or None once all are placed."""
        return self.queue[0] if self.queue else None

    def valid(self, task: int, machine: int) -> bool:
        """Whether the machine exists in the cluster and can hold the task."""
        return 0 <= machine < self.num_machines and self.tasks[task].exec_time[machine] is not None

    def fallback(self, task: int) -> int:
        """The fitting machine that frees up first (QSimPy's greedy shortest-wait baseline)."""
        fitting = [m for m in range(self.num_machines) if self.valid(task, m)]
        return min(fitting, key=lambda m: (self.free_at[m], m))

    def step(self, action: Action) -> StepResult:
        """Place the current task on the chosen QNode, or requeue it if that QNode cannot hold it."""
        machine = int(action)
        task = self.queue[0]
        if not self.valid(task, machine):
            self.attempts[task] += 1
            self.queue.rotate(-1)
            reward = self.failure_reward(task)
        else:
            wait, duration = self.free_at[machine], self.tasks[task].exec_time[machine]
            assert duration is not None  # valid() checked that the task fits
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
        """Feature vector of the task to place and the cluster (subclass hook)."""
        raise NotImplementedError

    def success_reward(self, task: int, machine: int, wait: float, duration: float) -> float:
        """Reward for placing the task (subclass hook)."""
        raise NotImplementedError

    def failure_reward(self, task: int) -> float:
        """Reward for choosing a QNode that cannot hold the task (subclass hook)."""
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


def schedule_with_policy(
    env: PlacementEnv,
    act: Callable[[np.ndarray], int],
    machine_names: list[str],
    scheduler_job: dict[str, SchedulerJobInfo],
) -> tuple[list[str], dict[str, int]]:
    """Run the policy on the episode and queue each job, one at a time, on its machine.

    Jobs are queued in placement order (`queue_one_at_a_time`). Returns
    (names of the tasks forced to `env.fallback`, placement attempts per task name).
    """
    forced = run_policy(env, act)
    attempts = {env.tasks[i].name: env.attempts[i] for i in range(len(env.tasks))}
    assignment = {env.tasks[task].name: machine_names[machine] for task, machine, _, _ in env.placements}
    queue_one_at_a_time(scheduler_job, assignment)
    return forced, attempts
