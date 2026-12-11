"""SCIM_MILQ_RL: a PPO agent that edits a first-fit-decreasing timeslot schedule.

After Seitz, Geiger, Mendl et al., "SCIM MILQ: An HPC Quantum Scheduler" (QCE 2024,
arXiv:2404.03512), Sec. V-B, and its prototype (github.com/qc-tum/milq, branch
classical-scheduling, src/scheduling/learning). The environment, its actions (Cut, Move,
Swap, Terminate) and the reward R = -(mu P_max + nu sum f) are in
`src/qsched/algorithms/learned/ml/scim_env.py`. This class builds the episode for the batch,
rolls out a trained Stable-Baselines3 PPO policy deterministically (as the prototype's
`run_model`) and schedules the result exactly as SCIM_MILQ_Meta does: one batch per
timeslot, timeslots in order behind a barrier, cuts generated only for the final
schedule.

Shared with SCIM_MILQ_Meta (same paper): processing times p(i, m), Eq. (7) cost P_max
with priorities, the FFD start (the prototype's initial schedule cuts only circuits
larger than every QPU, which PreSchedulePhase has already done, so it is the uncut
FFD), and a piece's run time when the agent cuts.

Choices where the paper or prototype leaves a value open, or where this environment
differs:
- Noise f_i (Eq. 4): max over the machines of 1 - success probability of the job
  compiled for it (`estimators.success_probability`), instead of Mapomatic's score; a
  piece gets f_root x depth(piece) / depth(root), as in Eq. 4.
- Rollout: at most `max_steps` (1000, the prototype's) steps or until Terminate. The
  prototype returns the last schedule even if infeasible; here an infeasible end state
  falls back to the last feasible state of the rollout (the start is feasible), whose
  cuts are kept with it.
- Reward: the relative cost saved at each step (`reward="improvement"`), not the paper's
  -(mu P_max + nu sum f) charged at every step (`reward="cost"`). Under the paper's
  reward terminating at once is the best policy, and the trained agent did exactly that,
  returning the FFD start unchanged; see `ml/scim_env.py`. The policy trained on the
  paper's reward is kept in checkpoints/SCIM_MILQ_RL/paper_reward/ (point `model_path`
  at its model.zip to run it). `reward` only shapes training: inference never reads it.
- Training is `experiments/train/scim_milq_rl.py`; without a policy at `model_path` the
  algorithm stops with an error. PPO uses SB3's MlpPolicy defaults, as the prototype,
  and samples actions through masks (sb3-contrib's MaskablePPO,
  `ScimSchedulingEnv.action_masks`), as the prototype samples its Dict action. A plain
  PPO checkpoint (paper_reward/, trained unmasked) still loads and runs without masks.

Notation in the code: the environment's symbols are listed in `ml/scim_env.py`, the
shared cost's in `optimizers/scim_milq_meta.py`. Here f_i (Eq. 4) of a root job is
`_noise(info, machines)`.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

from qsched.algorithms.estimators import estimated_fidelity, fits, is_calibrated
from qsched.algorithms.optimizers.scim_milq_meta import SCIM_MILQ_Meta
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.paths import CHECKPOINTS_DIR

if TYPE_CHECKING:  # imported lazily at run time: it loads torch
    import numpy as np
    from sb3_contrib import MaskablePPO
    from stable_baselines3 import PPO

    from qsched.algorithms.learned.ml.scim_env import ScimSchedulingEnv

DEFAULT_MODEL_PATH = CHECKPOINTS_DIR / "SCIM_MILQ_RL" / "model.zip"


def _is_masked(model_path: Path) -> bool:
    """Whether an SB3 checkpoint holds a MaskablePPO policy (its policy class comes from sb3_contrib).

    Raises:
        ValueError: the file is not an SB3 checkpoint (not a zip, or no JSON `data` entry).
    """
    try:
        with zipfile.ZipFile(model_path) as archive:
            data = json.loads(archive.read("data"))
        policy_class = data.get("policy_class", {})
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as error:
        raise ValueError(
            f"SCIM_MILQ_RL: '{model_path}' is not a Stable-Baselines3 checkpoint (a model.zip saved by "
            "`experiments/train/scim_milq_rl.py`); check algorithm_params.SCIM_MILQ_RL.model_path."
        ) from error
    return isinstance(policy_class, dict) and str(policy_class.get("__module__", "")).startswith("sb3_contrib")


@register_algorithm("SCIM_MILQ_RL")
class SCIM_MILQ_RL(SCIM_MILQ_Meta):
    """PPO schedule editor of SCIM MILQ (QCE 2024)."""

    def __init__(
        self,
        model_path: str | None = None,
        max_steps: int = 1000,
        penalty: float = 5.0,
        mu: float = 0.5,
        nu: float = 5.0,
        max_jobs: int = 128,
        max_slots: int = 1024,
        reward: str = "improvement",
        alpha: float = 1.0,
        aggregation: str = "max",
        seed: int = 0,
    ):
        super().__init__(num_iterations=0, alpha=alpha, aggregation=aggregation, schemes=("greedy",), seed=seed)
        if max_steps < 1 or max_jobs < 1 or max_slots < 1:
            raise ValueError("max_steps, max_jobs and max_slots must be >= 1.")
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.max_steps, self.penalty, self.mu, self.nu = int(max_steps), float(penalty), float(mu), float(nu)
        self.max_jobs, self.max_slots, self.reward = int(max_jobs), int(max_slots), str(reward)
        self.steps = 0
        self.fell_back = False
        self._policy: MaskablePPO | PPO | None = None  # loaded by prepare()

    def prepare(self, machines: dict[str, MachineCharacteristic] | None = None) -> None:
        """Load the trained policy (and torch / SB3) before scheduling starts; the schedule
        phase calls this outside the latency measurement."""
        if self._policy is None:
            self._policy = self._load_policy()

    def make_env(
        self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]
    ) -> ScimSchedulingEnv:
        """The episode for this batch (also what a training script steps through)."""
        from qsched.algorithms.learned.ml.scim_env import ScimSchedulingEnv

        self._setup(machines)
        initial = self._initialise(scheduler_job, machines)[0]
        noise = {name: self._noise(job.job_info, machines) for name, job in scheduler_job.items()}
        return ScimSchedulingEnv(
            self, scheduler_job, machines, initial, noise, max_steps=self.max_steps, penalty=self.penalty, mu=self.mu,
            nu=self.nu, max_jobs=self.max_jobs, max_slots=self.max_slots, reward=self.reward,
        )

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Roll out the trained policy from the FFD schedule and run its final timeslots."""
        if not scheduler_job:
            return scheduler_job
        self.prepare(machines)
        policy = self._policy
        if policy is None:
            raise RuntimeError("SCIM_MILQ_RL: prepare() did not load the policy.")
        env = self.make_env(scheduler_job, machines)
        if policy.action_space != env.action_space:
            raise ValueError(
                f"SCIM_MILQ_RL: policy at '{self.model_path}' acts in {policy.action_space}, "
                f"the environment in {env.action_space}; set max_jobs / max_slots as in training."
            )
        observation, _ = env.reset(seed=self.seed)
        fallback = (env.schedule.copy(), dict(env.cuts))
        self.steps, self.fell_back = 0, False
        while True:
            action, _ = self._predict(policy, observation, env)
            observation, _, terminated, truncated, _ = env.step(action)
            self.steps += 1
            if env.feasible():
                fallback = (env.schedule.copy(), {k: list(v) for k, v in env.cuts.items()})
            if terminated or truncated:
                break
        schedule, cuts = (env.schedule, env.cuts) if env.feasible() else fallback
        self.fell_back = not env.feasible()
        self.best_cost = self.cost(schedule)[0]
        return self._apply(scheduler_job, schedule, cuts)

    @staticmethod
    def _predict(
        policy: MaskablePPO | PPO, observation: np.ndarray, env: ScimSchedulingEnv
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
        """The deterministic action; a masked policy picks only among `env.action_masks()`."""
        from sb3_contrib import MaskablePPO

        if isinstance(policy, MaskablePPO):
            return policy.predict(observation, action_masks=env.action_masks(), deterministic=True)
        return policy.predict(observation, deterministic=True)

    def _load_policy(self) -> MaskablePPO | PPO:
        """MaskablePPO, or plain PPO for a checkpoint trained without masks (paper_reward/)."""
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"SCIM_MILQ_RL: no trained policy at '{self.model_path}'. Train one with "
                "`python experiments/train/scim_milq_rl.py` or pass algorithm_params.SCIM_MILQ_RL.model_path."
            )
        from sb3_contrib import MaskablePPO
        from stable_baselines3 import PPO

        return (MaskablePPO if _is_masked(self.model_path) else PPO).load(self.model_path, device="cpu")

    @staticmethod
    def _noise(info: JobInfo, machines: dict[str, MachineCharacteristic]) -> float:
        """Eq. 4 at the root: the worst error over the machines the job fits."""
        errors = [
            1.0 - estimated_fidelity(info, machine)
            for machine in machines.values() if fits(info, machine) and is_calibrated(machine)
        ]
        return max(errors, default=0.0)
