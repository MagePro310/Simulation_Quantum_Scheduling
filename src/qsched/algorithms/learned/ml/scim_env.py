"""Gym environment of SCIM MILQ's RL scheduler (Seitz et al., QCE 2024, Sec. V-B).

Reimplemented from the paper and its prototype (github.com/qc-tum/milq, branch
classical-scheduling, src/scheduling/learning/environment.py). An episode starts from a
feasible first-fit-decreasing schedule and edits it:

    action = (kind, i, j, t)
    kind 0  Cut      job i into sizes (j, n_i - j), both pieces stay in its timeslot
    kind 1  Move     job i to timeslot t (timeslots numbered machine by machine)
    kind 2  Swap     jobs i and j
    kind 3  Terminate
    reward  R = -(mu P_max + nu sum_i f_i)          (Eq. 11; mu = 0.5, nu = 5, Table III)
            x penalty (5) after an invalid action, -1e9 for terminating infeasibly
    observation (P_max, sum_i f_i), as the prototype's

Jobs are numbered machine by machine, timeslot by timeslot. Each machine has as many
timeslots as there were jobs at the start, so a move can open a new timeslot. Moves and
swaps may exceed a machine's capacity (the prototype allows it until Terminate).

Choices that differ from the prototype:
- A MultiDiscrete action space instead of a flattened Dict sampled through masks; the
  same four actions and three indices. Index ranges are fixed by `max_jobs` and
  `max_slots` (the prototype used 10^3 and 10^4), so one trained policy fits workloads
  up to that size; an index beyond the current schedule is an invalid action.
- The paper's reward sign (Eq. 11); the prototype adds the noise term (-P + 10 f).
- Only an uncut root circuit can be cut (`SchedulingCutterHelper.can_cut`), at most
  once, into the cheapest placement for the two sizes, within the subexperiment budget.

Notation in the code (`ScimSchedulingEnv`):
    action            `action` = (kind, i, j, t), over `spaces.MultiDiscrete([4, max_jobs,
                      max_jobs, max_slots])`; handled by `_cut`, `_move`, `_swap`
    P_max             `core._cost(schedule)[0]` (SCIM_MILQ_Meta's Eq. 7)
    f_i, sum_i f_i    `noise[root] * depth_ratio` per proxy, summed by `total_noise`
    mu, nu, penalty   `mu`, `nu`, `penalty`;  R: `reward` in `step`
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

CUT, MOVE, SWAP, TERMINATE = range(4)
INFEASIBLE_TERMINATION = -1e9


class ScimSchedulingEnv(gym.Env):
    """Edits a timeslot schedule held by a SCIM_MILQ_Meta-style core (see SCIM_MILQ_RL)."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        core,
        scheduler_job,
        machines,
        initial,
        noise: dict[str, float],
        max_steps: int = 1000,
        penalty: float = 5.0,
        mu: float = 0.5,
        nu: float = 5.0,
        max_jobs: int = 128,
        max_slots: int = 1024,
    ):
        super().__init__()
        self.core, self.scheduler_job, self.machines = core, scheduler_job, machines
        self.noise = noise
        self.max_steps, self.penalty, self.mu, self.nu = int(max_steps), float(penalty), float(mu), float(nu)
        self.observation_space = spaces.Box(0.0, np.inf, shape=(2,), dtype=np.float64)
        self.action_space = spaces.MultiDiscrete([4, max_jobs, max_jobs, max_slots])
        num_jobs = sum(len(slot) for machine in initial.machines for slot in machine)
        self._initial = initial.copy().prune()
        for machine in self._initial.machines:  # as many timeslots per machine as jobs
            machine.extend([] for _ in range(max(num_jobs - len(machine), 0)))
        self.reset()

    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Start an episode from the initial FFD schedule, no cuts."""
        super().reset(seed=seed)
        self.schedule = self._initial.copy()
        self.cuts: dict[str, list[int]] = {}
        self.steps = 0
        return self._observation(), {}

    def step(self, action):
        """Apply (kind, i, j, t) and return the Eq. 11 reward."""
        kind, i, j, t = (int(a) for a in action)
        valid = True
        if kind == CUT:
            valid = self._cut(i, j)
        elif kind == MOVE:
            valid = self._move(i, t)
        elif kind == SWAP:
            valid = self._swap(i, j)
        terminated = kind == TERMINATE
        self.steps += 1
        truncated = self.steps >= self.max_steps
        observation = self._observation()
        reward = -(self.mu * observation[0] + self.nu * observation[1]) * (1.0 if valid else self.penalty)
        if terminated and not self.feasible():
            reward = INFEASIBLE_TERMINATION
        return observation, float(reward), terminated, truncated, {"valid": valid}

    def feasible(self) -> bool:
        """Whether every timeslot fits its machine."""
        return self.core._feasible(self.schedule)

    def total_noise(self) -> float:
        """sum_i f_i of the current schedule (Eq. 4 per job or piece)."""
        proxies = self.core._proxies
        return sum(
            self.noise.get(proxies[pid].root, 0.0) * proxies[pid].depth_ratio
            for machine in self.schedule.machines for slot in machine for pid in slot
        )

    # ------------------------------------------------------------------

    def _observation(self) -> np.ndarray:
        return np.array([self.core._cost(self.schedule)[0], self.total_noise()], dtype=np.float64)

    def _locate(self, index: int) -> tuple[int, int, int] | None:
        count = 0
        for m, machine in enumerate(self.schedule.machines):
            for s, slot in enumerate(machine):
                if index < count + len(slot):
                    return m, s, index - count
                count += len(slot)
        return None

    def _slot(self, index: int) -> list[int] | None:
        count = 0
        for machine in self.schedule.machines:
            if index < count + len(machine):
                return machine[index - count]
            count += len(machine)
        return None

    def _cut(self, i: int, size: int) -> bool:
        where = self._locate(i)
        if where is None:
            return False
        m, s, k = where
        slot = self.schedule.machines[m][s]
        proxy = self.core._proxies[slot[k]]
        job = self.scheduler_job.get(proxy.name)
        n = proxy.width
        if (
            job is None or proxy.root != proxy.name or proxy.name in self.cuts
            or not SchedulingCutterHelper.can_cut(job) or n < 3 or size < 2 or n - size < 2
        ):
            return False
        pieces = self.core._pieces(proxy.name, job, [size, n - size], self.machines)
        if pieces is None:
            return False
        slot.pop(k)
        slot.extend(pieces)
        self.cuts[proxy.name] = [size, n - size]
        return True

    def _move(self, i: int, t: int) -> bool:
        where, target = self._locate(i), self._slot(t)
        if where is None or target is None:
            return False
        m, s, k = where
        target.append(self.schedule.machines[m][s].pop(k))
        return True

    def _swap(self, i: int, j: int) -> bool:
        first, second = self._locate(i), self._locate(j)
        if first is None or second is None:
            return False
        a = self.schedule.machines[first[0]][first[1]]
        b = self.schedule.machines[second[0]][second[1]]
        a[first[2]], b[second[2]] = b[second[2]], a[first[2]]
        return True


# ---------------------------------------------------------------------- training helpers

def workload_env(seed: int, max_jobs: int = 128, max_slots: int = 1024, max_machines: int | None = None,
                 max_workload_jobs: int | None = None, **env_params) -> ScimSchedulingEnv | None:
    """The SCIM_MILQ_RL episode of training or validation workload `seed` (`workloads.py`);
    None if no job survived the mandatory cut or the workload exceeds the action space."""
    from qsched.algorithms.learned.ml.workloads import describe_workload, draw_workload
    from qsched.algorithms.learned.scim_milq_rl import SCIM_MILQ_RL

    config, jobs, machines = draw_workload(seed, max_machines=max_machines, max_jobs=max_workload_jobs)
    if not jobs or len(jobs) > max_jobs or len(jobs) * len(machines) > max_slots:
        return None
    env = SCIM_MILQ_RL(max_jobs=max_jobs, max_slots=max_slots, **env_params).make_env(jobs, machines)
    return describe_workload(env, seed, config, jobs, machines)


def pool_env(seeds, pool_seed: int = 0, **kwargs):
    """An EnvPool over the workloads of `seeds`, built where it runs (a SubprocVecEnv worker
    builds its own share, since these environments hold backends and circuits)."""
    from qsched.algorithms.learned.ml.training import EnvPool

    envs = [env for env in (workload_env(seed, **kwargs) for seed in seeds) if env is not None]
    return EnvPool(envs, seed=pool_seed)


def rollout(env: ScimSchedulingEnv, act) -> dict[str, float]:
    """One deterministic episode as SCIM_MILQ_RL.execute runs it: the result is the last
    feasible schedule if the episode ends infeasible. Costs are Eq. 7 (the core's)."""
    observation, _ = env.reset()
    initial_cost, initial_noise = float(observation[0]), float(observation[1])
    best = (initial_cost, initial_noise)
    total, steps, valid = 0.0, 0, 0
    while True:
        observation, reward, terminated, truncated, info = env.step(act(observation))
        total, steps, valid = total + reward, steps + 1, valid + int(info["valid"])
        if env.feasible():
            best = (float(observation[0]), float(observation[1]))
        if terminated or truncated:
            break
    feasible_end = env.feasible()
    return {
        "return": total, "steps": steps, "valid_actions": valid / steps,
        "cost_ratio": best[0] / initial_cost if initial_cost > 0 else 1.0,
        "noise_ratio": best[1] / initial_noise if initial_noise > 0 else 1.0,
        "fell_back": float(not feasible_end), "cuts": float(len(env.cuts)),
    }
