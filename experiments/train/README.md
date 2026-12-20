# Training the learned algorithms

Four algorithms need trained weights before they run. Each has a script here that writes a model directory, `checkpoints/<Name>/` by default:

| Algorithm | Script | Learner | Status |
| --- | --- | --- | --- |
| QFOR | `qfor.py` | PPO (Stable-Baselines3), the paper's RLlib settings | `model.zip` |
| DRLQ | `drlq.py` | Rainbow DQN (`learned/ml/rainbow.py`), the paper's and QSimPy's RLlib settings, lr 1e-3 | `machines_<N>/model.pt`, one network per cluster size (2, 3, 4, 6) |
| FidelityGNN | `fidelity_gnn.py` | supervised GNN, masked MSE, early stopping | `model.pt` (run with `predictor: gnn`) |
| SCIM_MILQ_RL | `scim_milq_rl.py` | PPO with action masks (sb3-contrib's `MaskablePPO`), SB3 defaults as the prototype, reward `improvement` | `model.zip`; `paper_reward/` keeps the policy trained on the paper's reward |

```bash
python experiments/train/<script>.py --smoke --out /tmp/x   # pipeline check, 10-20 s
python experiments/train/<script>.py                        # full run into checkpoints/<Name>/
python experiments/train/<script>.py --help                 # every option, and the settings' sources
```

FidelityGNN differs from the others: it learns from labelled circuits, not episodes. Its corpus is MQT Bench families at 2-7 qubits, random circuits, and the pieces the mandatory cut makes in training workloads. Each circuit is labelled with Eq. 1 on every machine of `experiments/generate.yaml` (19): the model knows its machines by name, so a new one there needs a retraining (a test checks it). The corpus is split as the paper does (stratified, 30% test, then 80/20), and the run writes test MAE/MSE/RMSE/R² per device to `test_metrics.csv`. `dataset.pt` caches the labelled corpus for `--reuse-dataset`; it is not in git (35 MB), and a run without that option rebuilds it in about 2 minutes.

## Workloads and seeds

Training episodes draw their workloads from `workloads.yaml` in this directory (`src/qsched/algorithms/learned/ml/workloads.py`), kept apart from `experiments/generate.yaml` so that a change of the experiments does not change what the models learn:

- Each seed picks a scenario (`S1`-`S4` or a cell of `grid`) and a circuit family uniformly. `mixed`, `mixed_queue` and `mixed_cut` of the experiments are `S2`, `S3` and `S4`; the other scenarios of the experiments are outside this distribution.
- It then generates the jobs with the scenario's bounds, 1024 shots and the default cut budget, and applies the mandatory cut, as the pipeline does.

Seeds are split into three ranges:

- training: 10000 and up;
- validation: 20000 and up;
- evaluation: the seeds of `experiments/generate.yaml` (1-30, and 1001-1002 for its check suites).

`check_disjoint` stops a run that would train or validate on an evaluation seed.

The committed checkpoints were trained on the circuit families of `workloads.yaml`. The one
exception is `SCIM_MILQ_RL/paper_reward/`, kept for comparison, whose workloads had `qft` where
`workloads.yaml` has `qftentangled`.

## What a model directory holds

| File | Content |
| --- | --- |
| `model.zip` (`model.pt` for DRLQ and FidelityGNN) | The checkpoint with the best validation result; the algorithm loads this |
| `last.zip` (`last.pt` for DRLQ; none for FidelityGNN) | The checkpoint at the end of training |
| `train_log.csv` | One row per validation rollout (`--eval-every` steps): return, makespan, failed placements, forced tasks and mean fidelity, next to the Greedy baseline (earliest-free fitting QNode) |
| `train_config.json` | Arguments, hyperparameters, seed ranges, the workloads drawn, dependency versions, git commit, host and GPU, timings |

Training time doesn't count towards `schedule_latency`. Inference does: the algorithm loads the policy on the CPU and acts deterministically, so the same checkpoint gives the same schedule.

## Measured on the development laptop

The laptop has a Ryzen 5 5600H (6 cores) and an RTX 3050 4 GB.

| Script | Setup | Training |
| --- | --- | --- |
| `qfor.py` | About 3 s per 20 workloads, 4 workers | About 800 steps/s on the CPU; 500k steps take about 11 min |
| `drlq.py` | 400 + 40 workloads in about 1-2 min per size | 100k steps (the paper's) take about 4 min per size on the CPU, so 4 sizes take 20-25 min |
| `fidelity_gnn.py` | Labelling: about 6 compilations per circuit | GPU; ends by early stopping |
| `scim_milq_rl.py` | 4 SubprocVecEnv workers | About 900 steps/s; 1M steps take about 20 min |
