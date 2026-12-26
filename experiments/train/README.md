# Training the learned algorithms

Two algorithms need trained weights before they run. Each has a script here that writes a model directory, `checkpoints/<Name>/` by default:

| Algorithm | Script | Learner | Status |
| --- | --- | --- | --- |
| FidelityGNN | `fidelity_gnn.py` | supervised GNN, masked MSE, early stopping | `model.pt` (run with `predictor: gnn`) |
| SCIM_MILQ_RL | `scim_milq_rl.py` | PPO with action masks (sb3-contrib's `MaskablePPO`), SB3 defaults as the prototype, reward `improvement` | `model.zip`; `paper_reward/` keeps the policy trained on the paper's reward |

```bash
python experiments/train/<script>.py --smoke --out /tmp/x   # pipeline check, 10-20 s
python experiments/train/<script>.py                        # full run into checkpoints/<Name>/
python experiments/train/<script>.py --help                 # every option, and the settings' sources
```

FidelityGNN learns from labelled circuits, not episodes. Its corpus is MQT Bench families at 2-7 qubits, random circuits, and the pieces the mandatory cut makes in training workloads. Each circuit is labelled with Eq. 1 on every machine of `experiments/generate.yaml` (19): the model knows its machines by name, so a new one there needs a retraining (a test checks it). The corpus is split as the paper does (stratified, 30% test, then 80/20), and the run writes test MAE/MSE/RMSE/R² per device to `test_metrics.csv`. `dataset.pt` caches the labelled corpus for `--reuse-dataset`; it is not in git (35 MB), and a run without that option rebuilds it in about 2 minutes.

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
| `model.zip` (`model.pt` for FidelityGNN) | The checkpoint with the best validation result; the algorithm loads this |
| `last.zip` (none for FidelityGNN) | The checkpoint at the end of training |
| `train_log.csv` | SCIM_MILQ_RL: one row per validation rollout (`--eval-every` steps): return, steps, share of valid actions, cost and noise relative to the initial FFD schedule, share that fell back to the last feasible schedule, cuts. FidelityGNN: one row per epoch: training and validation MSE |
| `train_config.json` | Arguments, hyperparameters, seed ranges, the workloads drawn, dependency versions, git commit, host and GPU, timings |

Training time doesn't count towards `schedule_latency`. Inference does: the algorithm loads the policy on the CPU and acts deterministically, so the same checkpoint gives the same schedule.

## Measured on the development laptop

The laptop has a Ryzen 5 5600H (6 cores) and an RTX 3050 4 GB.

| Script | Setup | Training |
| --- | --- | --- |
| `fidelity_gnn.py` | Labelling: about 6 compilations per circuit | GPU; ends by early stopping |
| `scim_milq_rl.py` | 4 SubprocVecEnv workers | About 900 steps/s; 1M steps take about 20 min |
