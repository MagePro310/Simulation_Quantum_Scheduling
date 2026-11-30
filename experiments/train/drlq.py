#!/usr/bin/env python3
"""Train DRLQ's Rainbow DQN (Nguyen, Usman & Buyya, IEEE CLOUD 2024) and save it for the DRLQ algorithm.

    python experiments/train/drlq.py                  # every cluster size, into checkpoints/DRLQ/machines_<N>/
    python experiments/train/drlq.py --machines 3     # one size only
    python experiments/train/drlq.py --smoke --out /tmp/drlq   # a pipeline check in seconds

One network per cluster size N (the matrix's machine sets have 2, 3, 4 and 6 QNodes), as
QSimPy trains for its fixed five QNodes: its action space is exactly the N QNodes, with no
padding. The DRLQ algorithm loads machines_<N>/model.pt for a cluster of N machines. A
single network for up to 6 QNodes did not learn. On a 2- or 3-machine cluster most of its
actions point past the cluster, and each one costs Delta = -10. The discounted penalties
then fall below v_min = -10 for every action, so the C51 values of all actions pile up
on the lowest atom and the greedy action stops depending on the state (100k steps: a
constant action, about 26 failed placements per workload).

Episodes are DRLQ's placement environment (`src/qsched/algorithms/learning/drlq.py`) on
workloads drawn like the experiment matrix's (`learning/workloads.py`): training seeds
10000+, validation seeds 20000+, never an evaluation seed. The learner is
`learning/rainbow.py`. Every `--eval-every` steps the noise-free network is rolled out
on the validation workloads. The checkpoint with the best mean validation return is
`model.pt`, the last one `last.pt`. `train_log.csv` logs each evaluation next to the
Greedy baseline, and `train_config.json` records the settings, seeds, versions and commit.

Hyperparameters:
- From the paper (Fig. 2, tuned with Ray Tune): 10 atoms on [-10, 10], train batch 180,
  n_step 3, Delta -10, alpha 0.1, and 100,000 training steps per network.
- lr 1e-3, not the paper's 0.01. On 3-machine clusters, 0.01 settled on one constant
  action within 10k steps, while 1e-3 kept improving (30k steps: return 1.14 against
  0.69). `--lr 0.01` gives the paper's value.
- From QSimPy's RLlib run (params.json), which the paper leaves open:
  - gamma 0.99, double Q, dueling with a 256 head, noisy nets with sigma0 0.5;
  - a (256, 256) tanh trunk;
  - prioritized replay of 60000 with alpha 0.5, beta 0.5 and eps 3e-6;
  - target update every 500 steps, learning from step 1000;
  - gradient clip 40, Adam eps 1e-8;
  - epsilon-greedy from 1.0 to 0.02 over 10000 steps.
- The same params.json was run with n_step 5 and batch 78; the paper's tuned values win.
- train_freq 4 (one update per 4 environment steps) is ours: RLlib's "auto" rollout
  length depends on its worker setup.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_OUT = PROJECT_ROOT / "models" / "DRLQ"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="model directory (default checkpoints/DRLQ); each size goes to machines_<N>/")
    parser.add_argument("--machines", type=int, nargs="*", default=None,
                        help="cluster sizes to train (default: every size of the matrix's machine sets)")
    parser.add_argument("--timesteps", type=int, default=100_000, help="the paper's 100,000")
    parser.add_argument("--train-workloads", type=int, default=400)
    parser.add_argument("--val-workloads", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=5_000, help="steps between validation rollouts")
    parser.add_argument("--workers", type=int, default=4, help="processes building workloads (0 = in-process)")
    parser.add_argument("--max-jobs", type=int, default=None, help="leave out scenarios with more jobs")
    parser.add_argument("--n-step", type=int, default=3, help="paper 3; QSimPy's run 5")
    parser.add_argument("--batch-size", type=int, default=180, help="paper 180; QSimPy's run 78")
    parser.add_argument("--train-freq", type=int, default=4, help="environment steps per gradient step")
    parser.add_argument("--lr", type=float, default=1e-3, help="1e-3; the paper's 0.01 did not learn here")
    parser.add_argument("--gamma", type=float, default=0.99, help="QSimPy's RLlib run 0.99")
    parser.add_argument("--seed", type=int, default=0, help="network, replay and episode-sampling seed")
    parser.add_argument("--device", default="cpu", help="torch device for training (cpu or cuda)")
    parser.add_argument("--smoke", action="store_true",
                        help="1500 steps on 4 small workloads, 2 for validation: checks the pipeline")
    args = parser.parse_args(argv)
    if args.smoke:
        args.timesteps, args.train_workloads, args.val_workloads = 1500, 4, 2
        args.eval_every, args.max_jobs, args.workers = 500, 8, 0
        args.machines = args.machines or [2]
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    from qsched.algorithms.learning.drlq import cluster_sizes

    sizes = args.machines or cluster_sizes()
    for n in sizes:
        print(f"=== {n} machines ===", flush=True)
        train_size(args, n)
    return 0


def train_size(args, num_machines: int) -> None:
    import numpy as np

    from qsched.algorithms.learning.drlq import DEFAULT_NETWORK, save_checkpoint, workload_env
    from qsched.algorithms.learning.rainbow import RainbowConfig, RainbowLearner
    from qsched.algorithms.learning.training import CsvLog, EnvPool, build_envs, evaluate, greedy_act, write_metadata
    from qsched.algorithms.learning.workloads import TRAIN_SEEDS, VALIDATION_SEEDS, check_disjoint, load_matrix

    train_seeds = list(TRAIN_SEEDS[: args.train_workloads])
    val_seeds = list(VALIDATION_SEEDS[: args.val_workloads])
    check_disjoint(train_seeds + val_seeds, load_matrix())

    out = args.out / f"machines_{num_machines}"
    make = functools.partial(workload_env, num_machines=num_machines, max_jobs=args.max_jobs)
    started = time.perf_counter()
    train_envs = [env for env in build_envs(make, train_seeds, args.workers) if env is not None]
    val_envs = [env for env in build_envs(make, val_seeds, args.workers) if env is not None]
    build_seconds = time.perf_counter() - started
    print(f"Built {len(train_envs)} training and {len(val_envs)} validation workloads in {build_seconds:.0f} s")

    config = RainbowConfig(n_step=args.n_step, batch_size=args.batch_size, train_freq=args.train_freq,
                           lr=args.lr, gamma=args.gamma)
    pool = EnvPool(train_envs, seed=args.seed)
    obs_dim, num_actions = pool.observation_space.shape[0], int(pool.action_space.n)
    learner = RainbowLearner(obs_dim, num_actions, config, DEFAULT_NETWORK, seed=args.seed, device=args.device)

    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": "DRLQ", "num_machines": num_machines,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "rainbow": dataclasses.asdict(config),
        "network": DEFAULT_NETWORK,
        "train_seeds": [train_seeds[0], train_seeds[-1]],
        "validation_seeds": [val_seeds[0], val_seeds[-1]],
        "workloads": {"train": [e.workload for e in train_envs], "validation": [e.workload for e in val_envs]},
        "build_seconds": round(build_seconds, 1),
    }
    write_metadata(out, payload)

    log = CsvLog(out / "train_log.csv")
    greedy = evaluate(val_envs, greedy_act)
    best = {"return": -np.inf}
    losses: list[float] = []
    episodes = 0

    def save(path: Path) -> None:
        learner.online.cpu()
        save_checkpoint(path, learner.online, num_machines, extra={"steps": learner.steps})
        learner.online.to(learner.device)

    def report() -> None:
        measures = evaluate(val_envs, lambda env: learner.greedy)
        row = {"steps": learner.steps, "updates": learner.updates, "episodes": episodes,
               "seconds": round(time.perf_counter() - started, 1), "epsilon": round(learner.epsilon(), 4),
               "loss": round(float(np.mean(losses)), 6) if losses else float("nan")}
        row.update({f"val_{k}": round(v, 6) for k, v in measures.items()})
        row.update({f"greedy_{k}": round(v, 6) for k, v in greedy.items()})
        log.write(row)
        losses.clear()
        if measures["return"] > best["return"]:
            best.update(measures, steps=learner.steps)
            save(out / "model.pt")
        print(f"[{learner.steps:>7} steps] val return {measures['return']:.3f} (greedy {greedy['return']:.3f}), "
              f"completion {measures['completion']:.1f} s (greedy {greedy['completion']:.1f}), "
              f"failures {measures['failures']:.2f}, forced {measures['forced']:.2f}", flush=True)

    report()
    observation, _ = pool.reset()
    while learner.steps < args.timesteps:
        action = learner.explore(observation)
        next_observation, reward, terminated, truncated, _ = pool.step(action)
        loss = learner.observe(observation, action, reward, next_observation, terminated, truncated)
        if loss is not None:
            losses.append(loss)
        observation = next_observation
        if terminated or truncated:
            episodes += 1
            observation, _ = pool.reset()
        if learner.steps % args.eval_every == 0:
            report()
    if learner.steps % args.eval_every:
        report()
    save(out / "last.pt")

    payload.update({
        "best_validation": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best.items()},
        "greedy_validation": {k: round(v, 6) for k, v in greedy.items()},
        "episodes": episodes, "updates": learner.updates,
        "train_seconds": round(time.perf_counter() - started, 1),
    })
    write_metadata(out, payload)
    print(f"Best validation return {best['return']:.3f} at {best.get('steps')} steps -> {out / 'model.pt'}")


if __name__ == "__main__":
    sys.exit(main())
