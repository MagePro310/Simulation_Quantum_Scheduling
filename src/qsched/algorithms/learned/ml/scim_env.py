"""Gym environment of SCIM MILQ's RL scheduler (Seitz et al., QCE 2024, Sec. V-B).

Reimplemented from the paper and its prototype (github.com/qc-tum/milq, branch
classical-scheduling, src/scheduling/learning/environment.py). An episode starts from a
feasible first-fit-decreasing schedule and edits it:

    action = (kind, i, j, t)
    kind 0  Cut      job i into sizes (j, n_i - j), both pieces stay in its timeslot
    kind 1  Move     job i to timeslot t (timeslots numbered machine by machine)
    kind 2  Swap     jobs i and j
    kind 3  Terminate
    cost    C = mu P_max + nu sum_i f_i             (Eq. 11; mu = 0.5, nu = 5, Table III)
    reward  "improvement" (default, ours; see below):
                (C_ref before - C_ref after) / C_0 - invalid_cost after an invalid action,
                C_ref the cost of the latest feasible schedule, C_0 the FFD start's
            "cost" (the paper's Eq. 11 and the prototype's):
                -C every step, x penalty (5) after an invalid action,
                -1e9 for terminating infeasibly
    observation (P_max, sum_i f_i), as the prototype's

Why the default departs from the paper. Its reward charges the whole cost of the
current schedule at every step, so each extra step costs about C again: a policy that
terminates at once collects -C_0, and any edit that saves less than half the cost
lowers the return. On all 20 validation workloads terminating at once returns more than
any feasible single Move followed by Terminate; the best such Move saves at most 7.8% of
the cost (seed 20007: -6.9 against -12.7). PPO learned exactly that: the policy trained
on "cost" terminates at step 1 and returns the FFD start unchanged
(checkpoints/SCIM_MILQ_RL/paper_reward/). In 18 of its 22 validation rollouts it does so
on every workload; in the other 4 (200k-350k steps) it repeats an invalid action for 1000
steps on one of them, which changes nothing either. With "improvement" the return of an
episode is the relative cost saved by the schedule `SCIM_MILQ_RL.execute` returns
(the latest feasible one), so editing pays exactly when it helps. An infeasible
intermediate state earns nothing until the schedule is feasible again, since execute
would fall back to the latest feasible one.

With both changes (masks and "improvement", 1M steps) the agent edits: its best
checkpoint lowers P_max to 0.976 of the FFD start on average over the 20 validation
workloads, against 0.907 for SCIM_MILQ_Meta's scatter search. The gain comes from 2 of
them (0.588 and 0.924); on 14 it still terminates at once. The observation is the
paper's two numbers (P_max, sum f), which say nothing about which job to move, so a
stronger agent would need a richer observation than the paper's.

Jobs are numbered machine by machine, timeslot by timeslot. Each machine has as many
timeslots as there were jobs at the start, so a move can open a new timeslot. Moves and
swaps may exceed a machine's capacity (the prototype allows it until Terminate).

Choices that differ from the prototype:
- A MultiDiscrete action space instead of a flattened Dict; the same four actions and
  three indices. Index ranges are fixed by `max_jobs` and `max_slots` (the prototype
  used 10^3 and 10^4), so one trained policy fits workloads up to that size. Like the
  prototype, actions are sampled through masks (`action_masks`, for sb3-contrib's
  MaskablePPO): only the current schedule's jobs and timeslots and the cut sizes of its
  widest job. Unmasked, a random Move on 8 jobs and 3 machines is valid about 0.15% of
  the time, and the agent learned to terminate at once even under "improvement".
- The paper's reward sign (Eq. 11); the prototype adds the noise term (-P + 10 f).
- Only an uncut root circuit can be cut (`SchedulingCutterHelper.can_cut`), at most
  once, into the cheapest placement for the two sizes, within the subexperiment budget.

Notation in the code (`ScimSchedulingEnv`):
    action            `action` = (kind, i, j, t), over `spaces.MultiDiscrete([4, max_jobs,
                      max_jobs, max_slots])`; handled by `_cut`, `_move`, `_swap`
    P_max             `core.cost(schedule)[0]` (SCIM_MILQ_Meta's Eq. 7)
    f_i, sum_i f_i    `noise[root] * depth_ratio` per proxy, summed by `total_noise`
    mu, nu, penalty   `mu`, `nu`, `penalty`;  R: `_reward` (`reward` selects the form)
    C, C_ref, C_0     `_cost_value`, `_reference_cost`, `_initial_cost`
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

if TYPE_CHECKING:
    from qsched.algorithms.learned.ml.training import EnvPool
    from qsched.algorithms.optimizers.scim_milq_meta import SCIM_MILQ_Meta, _Schedule
    from qsched.core.job import SchedulerJobInfo
    from qsched.core.machine import MachineCharacteristic

CUT, MOVE, SWAP, TERMINATE = range(4)
INFEASIBLE_TERMINATION = -1e9
REWARDS = ("improvement", "cost")


class ScimSchedulingEnv(gym.Env):
    """Edits a timeslot schedule held by a SCIM_MILQ_Meta-style core (see SCIM_MILQ_RL)."""

    metadata: dict[str, Any] = {"render_modes": []}
    workload: dict[str, int | str] | None = None  # which training workload it holds (workloads.py)

    def __init__(
        self,
        core: SCIM_MILQ_Meta,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
        initial: _Schedule,
        noise: dict[str, float],
        max_steps: int = 1000,
        penalty: float = 5.0,
        mu: float = 0.5,
        nu: float = 5.0,
        max_jobs: int = 128,
        max_slots: int = 1024,
        reward: str = "improvement",
        invalid_cost: float = 0.01,
    ) -> None:
        super().__init__()
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}, got {reward!r}.")
        self.core, self.scheduler_job, self.machines = core, scheduler_job, machines
        self.noise = noise
        self.max_steps, self.penalty, self.mu, self.nu = int(max_steps), float(penalty), float(mu), float(nu)
        self.reward, self.invalid_cost = reward, float(invalid_cost)
        self.observation_space = spaces.Box(0.0, np.inf, shape=(2,), dtype=np.float64)
        self.action_space: spaces.MultiDiscrete = spaces.MultiDiscrete([4, max_jobs, max_jobs, max_slots])
        num_jobs = sum(len(slot) for machine in initial.machines for slot in machine)
        self._initial = initial.copy().prune()
        for machine in self._initial.machines:  # as many timeslots per machine as jobs
            machine.extend([] for _ in range(max(num_jobs - len(machine), 0)))
        self.reset()

    # ------------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode from the initial FFD schedule, no cuts."""
        super().reset(seed=seed)
        self.schedule = self._initial.copy()
        self.cuts: dict[str, list[int]] = {}
        self.steps = 0
        observation = self._observation()
        self._initial_cost = self._cost_value(observation)
        self._reference_cost = self._initial_cost  # the FFD start is feasible
        return observation, {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply (kind, i, j, t) and return the reward (`reward` selects its form)."""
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
        reward = self._reward(observation, valid, terminated)
        return observation, float(reward), terminated, truncated, {"valid": valid}

    def _cost_value(self, observation: np.ndarray) -> float:
        """C = mu P_max + nu sum_i f_i of an observation."""
        return float(self.mu * observation[0] + self.nu * observation[1])

    def _reward(self, observation: np.ndarray, valid: bool, terminated: bool) -> float:
        cost = self._cost_value(observation)
        if self.reward == "cost":  # the paper's Eq. 11, as the prototype computes it each step
            if terminated and not self.feasible():
                return INFEASIBLE_TERMINATION
            return -cost * (1.0 if valid else self.penalty)
        previous = self._reference_cost
        if self.feasible():
            self._reference_cost = cost
        scale = self._initial_cost if self._initial_cost > 0 else 1.0
        return (previous - self._reference_cost) / scale - (0.0 if valid else self.invalid_cost)

    def feasible(self) -> bool:
        """Whether every timeslot fits its machine."""
        return self.core.is_feasible(self.schedule)

    def action_masks(self) -> np.ndarray:
        """Per-dimension masks of the MultiDiscrete action, concatenated (MaskablePPO's format).

        kind: all four; i: the jobs of the current schedule; j: a job index (Swap) or a
        cut size 2..n-2 of the widest job (Cut); t: the current timeslots. Dimensions are
        masked independently, so a few combinations are still invalid (a job cut twice,
        a cut size too large for that job); the environment rejects those.
        """
        n_jobs = sum(len(slot) for machine in self.schedule.machines for slot in machine)
        n_slots = sum(len(machine) for machine in self.schedule.machines)
        widest = max(
            (self.core.proxies[pid].width for machine in self.schedule.machines for slot in machine for pid in slot),
            default=0,
        )
        kinds = np.ones(4, dtype=bool)
        jobs = np.arange(self.action_space.nvec[1]) < n_jobs
        second = np.arange(self.action_space.nvec[2])
        second_mask = (second < n_jobs) | ((second >= 2) & (second <= widest - 2))
        slots = np.arange(self.action_space.nvec[3]) < n_slots
        return np.concatenate([kinds, jobs, second_mask, slots])

    def total_noise(self) -> float:
        """sum_i f_i of the current schedule (Eq. 4 per job or piece)."""
        proxies = self.core.proxies
        return sum(
            self.noise.get(proxies[pid].root, 0.0) * proxies[pid].depth_ratio
            for machine in self.schedule.machines for slot in machine for pid in slot
        )

    # ------------------------------------------------------------------

    def _observation(self) -> np.ndarray:
        return np.array([self.core.cost(self.schedule)[0], self.total_noise()], dtype=np.float64)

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
        proxy = self.core.proxies[slot[k]]
        job = self.scheduler_job.get(proxy.name)
        n = proxy.width
        if (
            job is None or proxy.root != proxy.name or proxy.name in self.cuts
            or not SchedulingCutterHelper.can_cut(job) or n < 3 or size < 2 or n - size < 2
        ):
            return False
        pieces = self.core.plan_pieces(proxy.name, job, [size, n - size], self.machines)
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
                 max_workload_jobs: int | None = None, **env_params: Any) -> ScimSchedulingEnv | None:
    """The SCIM_MILQ_RL episode of training or validation workload `seed` (`workloads.py`);
    None if no job survived the mandatory cut or the workload exceeds the action space."""
    from qsched.algorithms.learned.ml.workloads import draw_workload, workload_summary
    from qsched.algorithms.learned.scim_milq_rl import SCIM_MILQ_RL

    config, jobs, machines = draw_workload(seed, max_machines=max_machines, max_jobs=max_workload_jobs)
    if not jobs or len(jobs) > max_jobs or len(jobs) * len(machines) > max_slots:
        return None
    env = SCIM_MILQ_RL(max_jobs=max_jobs, max_slots=max_slots, **env_params).make_env(jobs, machines)
    env.workload = workload_summary(seed, config, jobs, machines)
    return env


def pool_env(seeds: Iterable[int], pool_seed: int = 0, **kwargs: Any) -> EnvPool:
    """An EnvPool over the workloads of `seeds`, built where it runs (a SubprocVecEnv worker
    builds its own share, since these environments hold backends and circuits)."""
    from qsched.algorithms.learned.ml.training import EnvPool

    envs = [env for env in (workload_env(seed, **kwargs) for seed in seeds) if env is not None]
    return EnvPool(envs, seed=pool_seed)


def rollout(env: ScimSchedulingEnv, act: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> dict[str, float]:
    """One deterministic episode as SCIM_MILQ_RL.execute runs it: the result is the last
    feasible schedule if the episode ends infeasible. Costs are Eq. 7 (the core's).

    `act(observation, masks)` returns the action; masks are `env.action_masks()`."""
    observation, _ = env.reset()
    initial_cost, initial_noise = float(observation[0]), float(observation[1])
    best = (initial_cost, initial_noise)
    total, steps, valid = 0.0, 0, 0
    while True:
        observation, reward, terminated, truncated, info = env.step(act(observation, env.action_masks()))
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
