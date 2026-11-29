# Experiments

Everything needed to produce the paper's results (`doc/main.tex`, Sections 6-7): the
experiment matrix, a runner that executes it with process isolation and resume, a
summarizer for the result tables, and a description of the dataset.

| File | Purpose |
|---|---|
| `matrix.yaml` | Algorithms and their groups, scenarios, machine clusters, circuit families and suites (`smoke`, `local`, `full`) |
| `run_experiments.py` | Expands a suite into runs and executes them in parallel, one process per run |
| `run_one.py` | Runs one algorithm on one config (started by `run_experiments.py`) |
| `summarize.py` | Means, 95% confidence intervals, Friedman tests and average ranks, overall and per algorithm group |
| `train/` | Training scripts for the four learned algorithms (see `train/README.md`) |
| `describe_dataset.py` | Regenerates `DATASET.md`: machines, circuit families, scenarios |
| `DATASET.md` | Generated description of the dataset (do not edit by hand) |

## The algorithms

`defaults.algorithms` lists 19 algorithms. `algorithm_groups` splits them for the analysis:

| Group | Algorithms | Why grouped |
|---|---|---|
| `baseline` | FFD, FFD_v2, Adaptive_FFD, LPT | This repository's own heuristics |
| `tier1` | QGroup, QuFlex, MILQ, SCIM_MILQ_Meta, SCIM_MILQ_RL, QCOEM, ResourceAware, FidelityGNN, CutAndShoot | Papers that schedule an offline batch on a heterogeneous cluster of independent QPUs |
| `tier2` | Qonductor, QOS, Ravi, Appel, DRLQ, QFOR | Online schedulers of the same cluster model, given the whole batch at t = 0 |

`run_experiments.py` refuses a matrix whose groups don't partition `defaults.algorithms`.

The four learned algorithms need their trained models in `models/`:
- FidelityGNN runs with `algorithm_params.FidelityGNN.predictor: gnn`, set in `defaults.scheduling`;
- SCIM_MILQ_RL, DRLQ and QFOR always need a model.

The models are committed with the code. To retrain them, see `train/README.md`. Training uses workload seeds 10000 and up, never an evaluation seed. Each run reports model loading as `setup_time`, kept out of `schedule_latency`.

## The dataset

A **run** is one algorithm scheduling one generated workload on one machine cluster.

- **Workload.** `num_jobs` circuits from one MQT Bench family (INDEP level, decomposed to
  standard 1- and 2-qubit gates), each with a qubit count drawn uniformly from the
  scenario's range by the run's seed, 1024 shots, all arriving at t = 0. Every seed is a
  new workload instance with a random submission order; the same seed gives the same
  workload to every algorithm.
- **Machines.** IBM fake backends: calibration snapshots of retired devices (gate and
  readout errors, T1/T2, gate durations, 250 us rep_delay), plus the engine's conditional
  crosstalk model (kappa = 2 by default).

| Scenario | Jobs | Cluster | Qubits per job | Jobs needing a mandatory cut |
|---|---|---|---|---|
| S1 small | 4 | Belem, Bogota | 2-7 | 33% |
| S2 medium | 8 | Belem, Bogota, Manila | 2-7 | 33% |
| S3 many jobs | 24 | Belem, Bogota, Manila | 2-6 | 20% |
| S4 large circuits | 12 | Belem, Bogota, Manila, Jakarta (7q) | 4-10 | 43% |

Families: `ghz`, `dj`, `qft` (capped at the largest machine), `grover` (capped at 5 qubits).
QFT and Grover couple every qubit pair, so any cut of them exceeds the cut budget and the
job would be rejected; the caps keep them runnable. See `DATASET.md` for per-size depth,
CX counts and cut costs, and per-backend calibration figures.

## Suites

| Suite | Experiments | Runs | Where |
|---|---|---|---|
| `smoke` | S1, GHZ, 2 seeds | 38 | Laptop, about 3 minutes with 4 workers |
| `local` | S1-S2 x GHZ, DJ x 5 seeds; kappa and policy samples on S1 | 608 | Laptop |
| `full` | `rq1_rq2_rq4`, `rq2_crosstalk`, `rq3_scaling`, `rq5_policies` | 22040 | Compute server |

`full` in detail:

| Experiment | Paper | Design | Runs |
|---|---|---|---|
| `rq1_rq2_rq4` | RQ1, RQ2, RQ4 | S1-S4 x {ghz, dj, qft, grover} x 30 seeds | 9120 |
| `rq2_crosstalk` | RQ2 | S2 x {ghz, dj} x kappa {1, 2, 3, 5} x 30 seeds | 4560 |
| `rq3_scaling` | RQ3 | n {4, 8, 16, 32, 64} x clusters {m2, m3, m4, m6} x GHZ x 10 seeds | 3800 |
| `rq5_policies` | RQ5 | S2 x {ghz, dj} x {strict, backfill} x {greedy, half} x 30 seeds | 4560 |

Each design is run for all 19 algorithms.

## Running on a laptop

```bash
conda activate scquan
python experiments/run_experiments.py --suite smoke --workers 4    # check the pipeline
python experiments/run_experiments.py --suite local --workers 4
python experiments/summarize.py experiments/results/local/runs.csv
```

## Running the full suite on a server

### 1. Environment

Use exactly the versions the results will be reported with (the paper's Section 6 lists
them, and every result row records them in `dependency_versions`):

```bash
git clone <repo> && cd Simulation_Quantum_Scheduling
conda create -n scquan python=3.12 -y && conda activate scquan
pip install -r requirements.txt && pip install -e .     # pinned versions (Qiskit 2.3.1)
python -c "import qiskit, qiskit_aer; print(qiskit.__version__, qiskit_aer.__version__)"
pytest tests                          # about 1-2 minutes; must pass before any long run
python experiments/run_experiments.py --suite smoke --workers 4
```

Keep the git tree clean (commit first): each row records `git_commit`, marked `-dirty`
when the source has local changes.

### 2. Plan

```bash
python experiments/run_experiments.py --suite full --dry-run
python experiments/run_experiments.py --suite full --dry-run --experiment rq3_scaling
```

Sizing:

- **Workers.** Each run is one process using one core most of the time (Aer and the
  transpiler use a few threads in bursts). Use `--workers` about equal to the number of
  physical cores, minus one or two.
- **Memory.** Most runs need under 1 GB. The heaviest are S4 (cut parents up to 10 qubits:
  reconstruction is O(4^n)) and `rq3_scaling` with 64 jobs (QGroup's MILP). Budget 2-3 GB
  per worker.
- **Time.** Wall time per run, measured on the development laptop (Ryzen 5 5600H, 4
  runs in parallel, seed 1) for all 19 algorithms:

  | Case | Typical run | Slowest runs |
  |---|---|---|
  | S1 GHZ | 5-12 s | CutAndShoot 12 s, FidelityGNN 11 s |
  | S3 Grover | 20-45 s | CutAndShoot 76 s |
  | S4 GHZ | 23-38 s | CutAndShoot 113 s |
  | S4 DJ | 290-335 s | CutAndShoot 576 s, FFD_v2 470 s, ResourceAware 450 s |
  | 64 jobs, m6, GHZ | 22-35 s | CutAndShoot 323 s, MILQ 198 s, FFD_v2 97 s, ResourceAware 74 s |

  - S4 DJ is slow for every algorithm, so the cost lies in execution, not in the
    scheduling decision. Its cut parents reach 10 qubits; the likely causes are their
    reconstruction (O(4^n)) and the joint execution of the subexperiments (not profiled).
  - Algorithms that cut more often (CutAndShoot, FFD_v2, ResourceAware, Adaptive_FFD)
    add to that.
  - The learned algorithms cost 1.5-4.6 s of model loading per run (`setup_time`).
  - MILQ uses most of its MILP time limit at 64 jobs (180 s of latency).

  Extrapolated from these runs, the whole `full` suite takes roughly 175 core-hours,
  about 6-7 hours on 30 workers. About a third of that is `rq1_rq2_rq4`'s S4 DJ block.
- **Timeout.** 1800 s per run (`--timeout` overrides). A run that times out is recorded
  as FAILED with reason `timeout` and is retried on the next invocation.

### 3. Run

Run detached, so a dropped SSH session does not stop it:

```bash
nohup python experiments/run_experiments.py --suite full --workers 30 > full.log 2>&1 &
tail -f full.log
```

or one experiment at a time:

```bash
python experiments/run_experiments.py --suite full --workers 30 --experiment rq1_rq2_rq4
```

On a SLURM cluster, a single node job is enough (the runner parallelises internally):

```bash
#!/bin/bash
#SBATCH --job-name=qsched-full
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=24:00:00
source ~/miniconda3/etc/profile.d/conda.sh && conda activate scquan
cd $SLURM_SUBMIT_DIR
python experiments/run_experiments.py --suite full --workers 30
```

**Resuming.** Re-run the same command. Runs already in `runs.csv` with status SUCCESS are
skipped; FAILED ones are retried (`--no-retry` to skip them too). The summarizer keeps the
last attempt of each run.

### 4. Output

`experiments/results/<suite>/` (gitignored; pass `--out DIR` to change it):

| Path | Content |
|---|---|
| `runs.csv` | One row per run: experiment coordinates (`run_id`, `experiment`, `scenario`, `benchmark`, `factors`, ...) followed by every column of `run_batch.py` |
| `configs/<run_id>.yaml` | The exact SimulationConfig of the run; rerun one with `python run_simulation.py -a <algo> -c <file>` |
| `json/<run_id>.json` | Full serialized result, including per-batch records |
| `logs/<run_id>.log` | Console output; read it for a FAILED run |
| `gantt/<run_id>.png` | Only with `--gantt` |
| `matrix.yaml` | Copy of the matrix the suite ran with |

Copy back `runs.csv` (and `json/` if per-batch detail is needed). The folder can be large
for `full`: `logs/` and `json/` grow to a few GB.

### 5. Summarize

```bash
python experiments/summarize.py experiments/results/full/runs.csv
```

writes next to `runs.csv`:

- `summary.csv`: per experiment x scenario x benchmark x factors x algorithm, the number of
  seeds and the mean, standard deviation and 95% confidence half-width of makespan,
  turnaround, waiting time, fidelity, utilization, cutting overhead, crosstalk exposure,
  scheduling latency, cutting time, setup time and success rate;
- `ranks.csv`: per group (`all`, `baseline`, `tier1`, `tier2`), block and metric, the
  Friedman p-value across the group's algorithms and each algorithm's average rank
  (1 = best), the inputs to the critical-difference diagrams;
- `group_ranks.csv`: per group and metric, each algorithm's rank averaged over all blocks.

The groups come from the copy of `matrix.yaml` saved next to `runs.csv`, or from
`experiments/matrix.yaml` if that copy has none. `--matrix` overrides both.

Averages of time and fidelity only cover succeeded jobs, so read them with `success_rate`.

## Changing the matrix

Edit `matrix.yaml`; every key maps onto `SimulationConfig` (see `configs/default_batch.yaml`):

- `algorithm_groups`: the analysis groups; they must partition `defaults.algorithms`;
- `defaults`: algorithms, shots, scheduling (including `algorithm_params`) and execution settings, timeout;
- `machine_sets`, `scenarios`, `benchmarks` (`max_qubits: fit` caps jobs at the largest
  machine of the cluster);
- `suites`: lists of experiments with `scenarios` (or a `grid` of `num_jobs` x `machines`),
  `benchmarks`, `seeds` (`"1-30"` or a list), optional `vary` (dotted config paths, all
  combinations) and optional `algorithms`.

Changing the matrix changes `run_id`s only where coordinates change, so finished runs are
reused. After editing, regenerate the dataset description with
`python experiments/describe_dataset.py`.
