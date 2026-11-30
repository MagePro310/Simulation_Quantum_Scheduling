#!/usr/bin/env python3
"""Train QFOR's PPO policy (Nguyen, Usman & Buyya, ACM TQC 2026) and save it for the QFOR algorithm.

    python experiments/train/qfor.py                  # full run into checkpoints/QFOR/
    python experiments/train/qfor.py --smoke --out /tmp/qfor   # under a minute, a pipeline check

Episodes are QFOR's placement environment (`src/qsched/algorithms/learning/qfor.py`) on
workloads drawn like the experiment matrix's (`learning/workloads.py`): training seeds
10000+, validation seeds 20000+, never an evaluation seed. Every `--eval-every` steps the
deterministic policy is rolled out on the validation workloads; the checkpoint with the
best mean validation return is `model.zip`, the last one `last.zip`. `train_log.csv`
logs each evaluation next to the Greedy baseline (earliest-free fitting QNode), and
`train_config.json` records the settings, seeds, dependency versions and commit.

PPO follows the paper (RLlib PPO): learning rate 1e-4, gamma 0.9, GAE lambda 0.95, clip
0.3, entropy coefficient 0.01, a train batch of 180 steps; otherwise RLlib's defaults:
30 SGD epochs over minibatches of 128, separate (256, 256) tanh policy and value
networks, value loss coefficient 1. Stable-Baselines3 has no adaptive KL penalty
(RLlib kl_coeff 0.2) or value clipping (vf_clip_param 10), and gradients are not
clipped (RLlib grad_clip None). The paper does not give the training length; the
default of 500k steps is ours.
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_OUT = PROJECT_ROOT / "models" / "QFOR"

PPO_PARAMS = {
    "learning_rate": 1e-4,
    "gamma": 0.9,
    "gae_lambda": 0.95,
    "clip_range": 0.3,
    "ent_coef": 0.01,
    "n_steps": 180,
    "batch_size": 128,
    "n_epochs": 30,
    "vf_coef": 1.0,
    "max_grad_norm": 1e10,
}
NET_ARCH = {"pi": [256, 256], "vf": [256, 256]}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="model directory (default checkpoints/QFOR)")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--train-workloads", type=int, default=400)
    parser.add_argument("--val-workloads", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=20_000, help="steps between validation rollouts")
    parser.add_argument("--workers", type=int, default=4, help="processes building workloads (0 = in-process)")
    parser.add_argument("--max-machines", type=int, default=6, help="action space; the largest cluster served")
    parser.add_argument("--max-jobs", type=int, default=None, help="leave out scenarios with more jobs")
    parser.add_argument("--beta", type=float, default=0.5, help="Eq. 17 time weight (the paper: 0.5 or 1.0)")
    parser.add_argument("--seed", type=int, default=0, help="PPO and episode-sampling seed")
    parser.add_argument("--device", default="cpu", help="torch device (an MLP this size runs faster on cpu)")
    parser.add_argument("--smoke", action="store_true",
                        help="2000 steps on 4 small workloads, 2 for validation: checks the pipeline in < 1 min")
    args = parser.parse_args(argv)
    if args.smoke:
        args.timesteps, args.train_workloads, args.val_workloads = 2000, 4, 2
        args.eval_every, args.max_jobs, args.workers = 1000, 8, 0
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    import warnings

    import numpy as np
    from stable_baselines3 import PPO

    # The paper's batch (180) is not a multiple of RLlib's minibatch (128); RLlib, like SB3,
    # then takes a last, shorter minibatch, so SB3's warning about it is expected
    warnings.filterwarnings("ignore", message="You have specified a mini-batch size")
    from stable_baselines3.common.callbacks import BaseCallback

    from qsched.algorithms.learning.qfor import workload_env
    from qsched.algorithms.learning.training import CsvLog, EnvPool, build_envs, evaluate, greedy_act, write_metadata
    from qsched.algorithms.learning.workloads import TRAIN_SEEDS, VALIDATION_SEEDS, check_disjoint, load_matrix

    train_seeds = list(TRAIN_SEEDS[: args.train_workloads])
    val_seeds = list(VALIDATION_SEEDS[: args.val_workloads])
    check_disjoint(train_seeds + val_seeds, load_matrix())

    make = functools.partial(workload_env, max_machines=args.max_machines, max_jobs=args.max_jobs, beta=args.beta)
    started = time.perf_counter()
    train_envs = [env for env in build_envs(make, train_seeds, args.workers) if env is not None]
    val_envs = [env for env in build_envs(make, val_seeds, args.workers) if env is not None]
    build_seconds = time.perf_counter() - started
    print(f"Built {len(train_envs)} training and {len(val_envs)} validation workloads in {build_seconds:.0f} s")

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": "QFOR",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "ppo": {**PPO_PARAMS, "net_arch": NET_ARCH, "activation": "tanh"},
        "train_seeds": [train_seeds[0], train_seeds[-1]],
        "validation_seeds": [val_seeds[0], val_seeds[-1]],
        "workloads": {"train": [e.workload for e in train_envs], "validation": [e.workload for e in val_envs]},
        "build_seconds": round(build_seconds, 1),
    }
    write_metadata(args.out, payload)

    import torch

    pool = EnvPool(train_envs, seed=args.seed)
    model = PPO(
        "MlpPolicy", pool, seed=args.seed, device=args.device, verbose=0,
        policy_kwargs={"net_arch": NET_ARCH, "activation_fn": torch.nn.Tanh}, **PPO_PARAMS,
    )

    log = CsvLog(args.out / "train_log.csv")
    greedy = evaluate(val_envs, greedy_act)
    best = {"return": -np.inf}

    def policy_act(env):
        return lambda observation: int(model.predict(observation, deterministic=True)[0])

    class Validation(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = 0

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self.next_eval += args.eval_every
                report(self.num_timesteps)
            return True

    def report(steps: int) -> None:
        measures = evaluate(val_envs, policy_act)
        row = {"steps": steps, "seconds": round(time.perf_counter() - started, 1)}
        row.update({f"val_{k}": round(v, 6) for k, v in measures.items()})
        row.update({f"greedy_{k}": round(v, 6) for k, v in greedy.items()})
        log.write(row)
        if measures["return"] > best["return"]:
            best.update(measures, steps=steps)
            model.save(args.out / "model.zip")
        print(f"[{steps:>8} steps] val return {measures['return']:.3f} (greedy {greedy['return']:.3f}), "
              f"failures {measures['failures']:.2f}, forced {measures['forced']:.2f}, "
              f"fidelity {measures['fidelity']:.4f} (greedy {greedy['fidelity']:.4f})", flush=True)

    model.learn(total_timesteps=args.timesteps, callback=Validation())
    report(model.num_timesteps)
    model.save(args.out / "last.zip")

    payload.update({
        "best_validation": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best.items()},
        "greedy_validation": {k: round(v, 6) for k, v in greedy.items()},
        "train_seconds": round(time.perf_counter() - started, 1),
    })
    write_metadata(args.out, payload)
    print(f"Best validation return {best['return']:.3f} at {best.get('steps')} steps -> {args.out / 'model.zip'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
