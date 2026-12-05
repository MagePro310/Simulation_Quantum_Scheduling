#!/usr/bin/env python3
"""Train SCIM MILQ's PPO schedule editor (Seitz et al., QCE 2024, Sec. V-B) for SCIM_MILQ_RL.

    python experiments/train/scim_milq_rl.py                  # full run into checkpoints/SCIM_MILQ_RL/
    python experiments/train/scim_milq_rl.py --smoke --out /tmp/scim   # a pipeline check

Episodes are `learned/ml/scim_env.py` on workloads drawn like the experiment matrix's
(`learned/ml/workloads.py`): training seeds 10000+, validation seeds 20000+, never an
evaluation seed. `--workers` SubprocVecEnv processes each build and step their own
share of the training workloads; these environments hold circuits and backends, and a
Cut action compiles. Every `--eval-every` steps the deterministic policy edits each
validation workload as SCIM_MILQ_RL.execute does. The log reports:
- the return;
- Eq. 7's cost of the result relative to the FFD start (`cost_ratio`, below 1 is better);
- the same for the noise term (`noise_ratio`);
- the share of episodes that ended infeasible (`fell_back`);
- the share of valid actions and the cuts made.
The checkpoint with the best mean validation return is `model.zip`.

Reward: `--reward improvement` (default) pays the relative cost each step saves;
`--reward cost` is the paper's Eq. 11, -(mu P_max + nu sum f) charged at every step,
under which terminating at once is optimal and the agent learns it within the first
evaluation (checkpoints/SCIM_MILQ_RL/paper_reward/). See `learned/ml/scim_env.py`.

PPO: Stable-Baselines3's defaults with MlpPolicy, as the prototype trains it
(src/scheduling/learning/train.py). These are lr 3e-4, n_steps 2048, batch 64, 10 epochs,
gamma 0.99, GAE 0.95, clip 0.2, and a (64, 64) tanh network. Actions are sampled through
masks (sb3-contrib's MaskablePPO, same defaults; `ScimSchedulingEnv.action_masks`), as the
prototype samples its Dict action through masks: unmasked, a random Move on 8 jobs and 3
machines is valid about 0.15% of the time, and the agent learned to terminate at once
under either reward. The action space
(max_jobs 128, max_slots 1024) must match SCIM_MILQ_RL's at inference. The paper gives no
training length; the default of 1M steps is ours.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from qsched.paths import CHECKPOINTS_DIR

DEFAULT_OUT = CHECKPOINTS_DIR / "SCIM_MILQ_RL"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="model directory (default checkpoints/SCIM_MILQ_RL)")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--train-workloads", type=int, default=200)
    parser.add_argument("--val-workloads", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=50_000, help="steps between validation rollouts")
    parser.add_argument("--workers", type=int, default=4, help="SubprocVecEnv processes (0 = one in-process env)")
    parser.add_argument("--max-jobs", type=int, default=128, help="action space; must match SCIM_MILQ_RL")
    parser.add_argument("--max-slots", type=int, default=1024, help="action space; must match SCIM_MILQ_RL")
    parser.add_argument("--max-steps", type=int, default=1000, help="episode length (the prototype's 1000)")
    parser.add_argument("--max-workload-jobs", type=int, default=None, help="leave out scenarios with more jobs")
    parser.add_argument("--n-steps", type=int, default=2048, help="rollout steps per environment (SB3 default)")
    parser.add_argument("--reward", choices=("improvement", "cost"), default="improvement",
                        help="improvement: relative cost saved per step (default); cost: the paper's Eq. 11 "
                             "charged every step, under which the agent learns to terminate at once")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="a few hundred steps on small workloads")
    args = parser.parse_args(argv)
    if args.smoke:
        args.timesteps, args.train_workloads, args.val_workloads = 256, 3, 2
        args.eval_every, args.max_workload_jobs, args.workers, args.max_steps = 128, 8, 0, 50
        args.n_steps = 128
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    import functools

    import numpy as np
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from qsched.algorithms.learned.ml.scim_env import pool_env, rollout, workload_env
    from qsched.algorithms.learned.ml.training import CsvLog, write_metadata
    from qsched.algorithms.learned.ml.workloads import TRAIN_SEEDS, VALIDATION_SEEDS, check_disjoint, load_matrix

    train_seeds = list(TRAIN_SEEDS[: args.train_workloads])
    val_seeds = list(VALIDATION_SEEDS[: args.val_workloads])
    check_disjoint(train_seeds + val_seeds, load_matrix())
    env_kwargs = {"max_jobs": args.max_jobs, "max_slots": args.max_slots, "max_steps": args.max_steps,
                  "max_workload_jobs": args.max_workload_jobs, "reward": args.reward}

    started = time.perf_counter()
    shares = max(args.workers, 1)
    makers = [functools.partial(pool_env, train_seeds[k::shares], pool_seed=args.seed + k, **env_kwargs)
              for k in range(shares)]
    # spawn, not fork: torch is already loaded here, and forked workers can deadlock
    vec_env = SubprocVecEnv(makers, start_method="spawn") if args.workers > 0 else DummyVecEnv(makers)
    val_envs = [env for env in (workload_env(seed, **env_kwargs) for seed in val_seeds) if env is not None]
    build_seconds = time.perf_counter() - started
    print(f"Started {shares} training environment(s) over {len(train_seeds)} seeds; "
          f"{len(val_envs)} validation workloads, in {build_seconds:.0f} s")

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": "SCIM_MILQ_RL",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "ppo": "sb3-contrib MaskablePPO, stable-baselines3 defaults, MlpPolicy",
        "train_seeds": [train_seeds[0], train_seeds[-1]],
        "validation_seeds": [val_seeds[0], val_seeds[-1]],
        "validation_workloads": [e.workload for e in val_envs],
        "build_seconds": round(build_seconds, 1),
    }
    write_metadata(args.out, payload)

    model = MaskablePPO("MlpPolicy", vec_env, n_steps=args.n_steps, seed=args.seed, device=args.device, verbose=0)
    log = CsvLog(args.out / "train_log.csv")
    best = {"return": -np.inf}

    def act(observation, masks):
        return model.predict(observation, action_masks=masks, deterministic=True)[0]

    def report(steps: int) -> None:
        results = [rollout(env, act) for env in val_envs]
        measures = {k: float(np.mean([r[k] for r in results])) for k in results[0]}
        log.write({"steps": steps, "seconds": round(time.perf_counter() - started, 1),
                   **{f"val_{k}": round(v, 6) for k, v in measures.items()}})
        if measures["return"] > best["return"]:
            best.update(measures, steps=steps)
            model.save(args.out / "model.zip")
        print(f"[{steps:>8} steps] val return {measures['return']:.4g}, cost ratio {measures['cost_ratio']:.3f}, "
              f"noise ratio {measures['noise_ratio']:.3f}, fell back {measures['fell_back']:.2f}, "
              f"valid {measures['valid_actions']:.2f}, cuts {measures['cuts']:.2f}", flush=True)

    class Validation(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = 0

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self.next_eval += args.eval_every
                report(self.num_timesteps)
            return True

    model.learn(total_timesteps=args.timesteps, callback=Validation())
    report(model.num_timesteps)
    model.save(args.out / "last.zip")
    vec_env.close()

    payload.update({
        "best_validation": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best.items()},
        "train_seconds": round(time.perf_counter() - started, 1),
    })
    write_metadata(args.out, payload)
    print(f"Best validation return {best['return']:.4g} at {best.get('steps')} steps -> {args.out / 'model.zip'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
