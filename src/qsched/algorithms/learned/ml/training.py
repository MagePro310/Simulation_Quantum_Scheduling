"""Shared pieces of the training scripts in experiments/train/.

- `build_envs`: one episode environment per workload seed, built in worker processes
  (compiling every job for every machine is the slow part), returned in seed order.
- `EnvPool`: a gym environment that starts each episode on a random one of them.
- `rollout`: one deterministic pass of a placement policy, with the measures the
  training logs report.
- `write_metadata` / `CsvLog`: what a model directory records besides the weights
  (train_config.json, train_log.csv), so a checkpoint says how it was made.
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import platform
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, SupportsFloat

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from stable_baselines3.common.callbacks import BaseCallback

    from qsched.algorithms.learned.ml.placement_env import PlacementEnv


def build_envs(make: Callable[[int], gym.Env], seeds: Sequence[int], workers: int = 0) -> list[gym.Env]:
    """make(seed) for every seed; in `workers` spawned processes when > 0 (make must be a
    picklable module-level function or partial). Spawned, not forked: the caller has often
    imported torch already, and a forked worker can deadlock on a lock held by one of its threads."""
    if workers <= 0:
        return [make(seed) for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(make, seeds, chunksize=1))


class EnvPool(gym.Env):
    """Each reset picks one of the environments uniformly (seeded); steps go to it."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, envs: Sequence[gym.Env], seed: int = 0):
        super().__init__()
        if not envs:
            raise ValueError("EnvPool needs at least one environment.")
        first = envs[0]
        for env in envs[1:]:
            if env.observation_space.shape != first.observation_space.shape or env.action_space != first.action_space:
                raise ValueError("every pooled environment needs the same observation and action spaces.")
        self.envs = list(envs)
        self.observation_space, self.action_space = first.observation_space, first.action_space
        self._rng = np.random.default_rng(seed)
        self.active = first

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        """Start an episode on one of the pooled environments, drawn at random."""
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.active = self.envs[int(self._rng.integers(len(self.envs)))]
        return self.active.reset()

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Step the environment of the current episode."""
        return self.active.step(action)

    def action_masks(self) -> np.ndarray:
        """The current episode's action masks (for MaskablePPO; only if its environment has them)."""
        masks = getattr(self.active, "action_masks", None)
        if masks is None:
            raise AttributeError(f"{type(self.active).__name__} has no action masks.")
        return masks()


def rollout(env: PlacementEnv, act: Callable[[np.ndarray], int]) -> dict[str, float]:
    """Place every task of a placement environment with `act` (deterministic), the way the
    algorithms do (`placement_env.run_policy`: past max_attempts, the fallback QNode).

    Returns the episode return, the makespan (latest QNode finish in the environment's
    time model), the total completion time (sum of wait + execution, DRLQ's objective),
    failed placements, forced tasks and, when the tasks carry per-QNode
    fidelity estimates (QFOR), the mean fidelity of the chosen QNodes.
    """
    observation, _ = env.reset()
    total, failures, forced = 0.0, 0, 0
    if not env.tasks:
        return {"return": 0.0, "makespan": 0.0, "completion": 0.0, "failures": 0, "forced": 0, "fidelity": float("nan")}
    while env.current is not None:
        task = env.current
        action = int(act(observation))
        if not env.valid(task, action):
            if env.attempts[task] >= env.max_attempts:
                action, forced = env.fallback(task), forced + 1
            else:
                failures += 1
        observation, reward, *_ = env.step(action)
        total += reward
    fidelities = [env.tasks[t].data["fidelity"][m] for t, m, _, _ in env.placements if "fidelity" in env.tasks[t].data]
    return {
        "return": total, "makespan": max(env.free_at, default=0.0),
        "completion": float(sum(wait + duration for _, _, wait, duration in env.placements)),
        "failures": failures, "forced": forced,
        "fidelity": float(np.mean(fidelities)) if fidelities else float("nan"),
    }


def greedy_act(env: PlacementEnv) -> Callable[[np.ndarray], int]:
    """The fitting QNode that frees up first (DRLQ's Greedy baseline)."""

    def act(observation: np.ndarray) -> int:
        task = env.current
        assert task is not None  # a policy is only asked while a task waits
        return env.fallback(task)

    return act


def evaluate(
    envs: Sequence[PlacementEnv], make_act: Callable[[PlacementEnv], Callable[[np.ndarray], int]]
) -> dict[str, float]:
    """Mean of each rollout measure over the environments."""
    results = [rollout(env, make_act(env)) for env in envs]
    means = {}
    for key in results[0]:
        values = [r[key] for r in results if not np.isnan(r[key])]
        means[key] = float(np.mean(values)) if values else float("nan")
    return means


def periodic_callback(every: int, report: Callable[[int], None]) -> BaseCallback:
    """A stable-baselines3 callback calling report(num_timesteps) at step 0 and then every `every` steps."""
    from stable_baselines3.common.callbacks import BaseCallback

    class _Periodic(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.next_eval = 0

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self.next_eval += every
                report(self.num_timesteps)
            return True

    return _Periodic()


def write_metadata(out_dir: str | Path, payload: dict[str, object]) -> Path:
    """train_config.json: the run's settings plus dependency versions, commit and host."""
    from qsched.utils.provenance import dependency_versions, git_commit

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torch

        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu only"
        versions = {"torch": str(torch.__version__)}
    except ImportError:
        device, versions = "unknown", {}
    try:
        import stable_baselines3

        versions["stable-baselines3"] = stable_baselines3.__version__
    except ImportError:
        pass
    record = {
        **payload,
        "dependency_versions": {**dependency_versions(), **versions},
        "git_commit": git_commit(),
        "host": {"platform": platform.platform(), "processor": platform.processor(), "gpu": device},
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path = out_dir / "train_config.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path


class CsvLog:
    """Appends one row per evaluation to train_log.csv (header from the first row)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        self.fields: list[str] | None = None

    def write(self, row: dict[str, object]) -> None:
        """Append one row, writing the header on the first call."""
        if self.fields is None:
            self.fields = list(row)
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, self.fields).writeheader()
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, self.fields).writerow(row)
