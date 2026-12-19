# Experiments

Everything needed to produce the paper's results (`paper/main.tex`, Sections 6-7): the
experiment matrix, a runner that executes it with process isolation and resume, a
summarizer for the result tables, and a description of the dataset.

Files are grouped by what they do; `matrix.yaml` stays at the top because every folder uses it.

| File | Purpose |
|---|---|
| `matrix.yaml` | Algorithms and their groups, scenarios, machine clusters, circuit families and suites (`smoke`, `local`, `full`) |
| `matrix_traits.yaml` | A second matrix: cases that each change one characteristic, to see which algorithm is good at what ([The trait matrix](#the-trait-matrix-which-algorithm-is-good-at-what)) |
| `run/run_experiments.py` | Expands a suite into runs and executes them in parallel, one process per run |
| `run/run_one.py` | Runs one algorithm on one config (started by `run_experiments.py`) |
| `analysis/summarize.py` | Means, 95% confidence intervals, Friedman tests and average ranks, overall and per algorithm group |
| `analysis/analyze.py` | Statistical tests and figures for the paper: Nemenyi critical differences, Wilcoxon + Holm, Spearman, Pareto fronts, factor effects, scaling heatmaps, Gantt charts |
| `analysis/analysis_stats.py`, `analysis/analysis_plots.py` | The tests and the figures `analyze.py` calls (not run directly) |
| `run/run_full.sh` | Runs a suite end to end on a server: environment check, tests, smoke, the suite with retries, summarize, analyze, archive |
| `run/estimate_time.py` | Reads a finished `check` suite of the trait matrix: failures, time per case, hours the longer suites will take; `run_full.sh` uses it to refuse a longer suite without a clean check |
| `analysis/strengths.py` | Rankings per case of the trait matrix, the effect of each characteristic, and the guesses made beforehand against the results |
| `train/` | Training scripts for the four learned algorithms (see `train/README.md`) |
| `dataset/describe_dataset.py` | Regenerates `dataset/DATASET.md`: machines, circuit families, scenarios |
| `dataset/DATASET.md` | Generated description of the dataset (do not edit by hand) |
| `tools/compare_runs.py` | Checks that a refactor left the JSON results of two directories unchanged (see `CONTRIBUTING.md`) |
| `results/` | Output of the runs, one folder per suite (gitignored) |

## The algorithms

`algorithm_groups` lists the 32 algorithms, split for the analysis; together, in this order,
they are what every experiment runs unless it lists its own `algorithms`:

| Group | Algorithms | Why grouped |
|---|---|---|
| `ours` | FFD, FFD_v2, Adaptive_FFD, LPT | This repository's own heuristics |
| `baseline_policies` | Greedy, Random, RoundRobin, ParallelRoundRobin, BestFidelity, SEF, FDF, QuCloudPlus, Vanilla, CutOnly, ShotwiseOnly | The simple policies the papers compare against (`analysis.planned_pairs` tests each paper against its own) |
| `offline_native` | QGroup, QuFlex, MILQ, SCIM_MILQ_Meta, SCIM_MILQ_RL, QCOEM, ResourceAware, FidelityGNN, CutAndShoot, NoTaDS, FitCut | Papers that solve this problem: an offline batch on a heterogeneous cluster of independent QPUs |
| `online_adapted` | Qonductor, QOS, Ravi, Appel, DRLQ, QFOR | Online schedulers of the same cluster model, given the whole batch at t = 0 (outside the setting they were designed for) |

The groups say how well an algorithm's paper fits the problem, not how well it performs.
`run_experiments.py` refuses a matrix that puts an algorithm in two groups.

`analysis.extra_groups` adds groups that are ranked the same way but may overlap the
partition; a member is a group or an algorithm name. The matrix has one:
`ours_vs_offline` = `ours` + `offline_native`, which ranks this repository's heuristics
against the papers that solve the same problem in one critical-difference diagram (RQ1).

The four learned algorithms need their trained models in `checkpoints/`:
- FidelityGNN runs with `algorithm_params.FidelityGNN.predictor: gnn`, set in `defaults.scheduling`
  (the one scheduling setting where the matrix differs from `SimulationConfig`'s defaults);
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

Families: `ghz`, `dj`, `qftentangled` (capped at the largest machine), `grover` (capped at 5 qubits).
`qftentangled` is QFT applied to a GHZ state. It replaces plain `qft`, whose output on
|0...0> is exactly uniform, so its fidelity is the same for every algorithm (Hellinger
fidelity against the uniform distribution: 1.0 for `qft`, about 0.81 for `qftentangled`).
QFT-type circuits and Grover couple every qubit pair, so any cut of them exceeds the cut
budget and the job would be rejected; the caps keep them runnable. See `dataset/DATASET.md` for per-size depth,
CX counts and cut costs, and per-backend calibration figures.

## Suites

| Suite | Experiments | Runs | Where |
|---|---|---|---|
| `smoke` | S1, GHZ, 2 seeds | 64 | Laptop, about 3 minutes with 4 workers |
| `local` | S1-S2 x GHZ, DJ x 5 seeds; kappa and policy samples on S1 | 1216 | Laptop |
| `full` | `rq1_rq2_rq4`, `rq2_crosstalk`, `rq3_scaling`, `rq5_policies` | 44800 | Compute server |
| `optimization` | `opt_levels`: S1-S2 x {ghz, dj, qftentangled, grover} x Qiskit level {0, 1, 2, 3} x 5 seeds | 5120 | Laptop (a few hours) or server |

`full` in detail:

| Experiment | Paper | Design | Runs |
|---|---|---|---|
| `rq1_rq2_rq4` | RQ1, RQ2, RQ4 | S1-S4 x {ghz, dj, qftentangled, grover} x 30 seeds | 15360 |
| `rq2_crosstalk` | RQ2 | S2 x {ghz, dj} x kappa {1, 2, 3, 5} x 30 seeds | 7680 |
| `rq3_scaling` | RQ3 | n {4, 8, 16, 32, 64} x clusters {m2, m3, m4, m6} x GHZ x 10 seeds | 6400 |
| `rq5_policies` | RQ5 | S2 x {ghz, dj} x {strict, backfill} x {greedy, half} x {gate, wire} cuts x 30 seeds | 15360 |

Each design is run for all 32 algorithms.

### Sensitivity to the transpiler level

Every compilation, the engine's batches and the algorithms' calibration estimates alike,
uses Qiskit's preset pass manager at `execution.optimization_level` (1 by default). The
`optimization` suite runs every algorithm at levels 0-3 on the same workload instances to
answer two questions:

- **Does an algorithm's result move with the level?** `factor_effects.csv` (per scenario x
  benchmark, Wilcoxon against level 1) and `factor_sensitivity.csv` / its heatmap (pooled).
  An algorithm that decides from compiled estimates (BestFidelity, QGroup, QuFlex, ...) can
  change its placement, not only its circuits, so its makespan can move far more than the
  compilation alone would explain.
- **Does the comparison between algorithms change?** `rank_stability.csv`: Kendall tau
  between the ranking at each level and the ranking at level 1 (1 = same order).

```bash
python experiments/run/run_experiments.py --suite optimization     # one run at a time (default --workers 1)
python experiments/analysis/summarize.py experiments/results/optimization/runs.csv
python experiments/analysis/analyze.py experiments/results/optimization/runs.csv
```

Runs execute one after another by default: each run (one algorithm on one workload)
finishes and is written to `runs.csv` before the next starts. Keep it that way when
`schedule_latency` matters: higher levels compile longer, and the algorithms that compile
to estimate (Greedy, BestFidelity, QGroup, QuFlex, ...) pay for it in latency. With
`--workers N` the outcomes (makespan, fidelity, ...) are identical, but the timings are
taken while N runs share the CPU: on the laptop with 6 workers they came out about twice
the sequential ones, and QuFlex came out faster at level 3 than at level 2 (sequentially
it rises with the level). One at a time, an S1 GHZ run takes about 2 s on the laptop; S2
and grover take longer, so the suite needs several hours. It resumes where it stopped if
interrupted.

Levels 1-3 run `VF2PostLayout`, whose ties can flip between processes (Known gotchas in
`docs/architecture.md`); level 0 does not. A difference of the size of those flips (under
0.01 % of makespan, about 0.001 fidelity) is not an effect of the level.

## Running on a laptop

```bash
conda activate scquan
python experiments/run/run_experiments.py --suite smoke --workers 4    # check the pipeline
python experiments/run/run_experiments.py --suite local --workers 4
python experiments/analysis/summarize.py experiments/results/local/runs.csv
```

## Running the full suite on a server

### Quick path: `run_full.sh`

Commit first (the script refuses uncommitted changes to code, matrix or models), then on
the server:

```bash
git clone <repo> && cd Simulation_Quantum_Scheduling
SETUP=1 nohup bash experiments/run/run_full.sh > run_full.out 2>&1 &   # first time: creates the env
nohup bash experiments/run/run_full.sh > run_full.out 2>&1 &           # later runs, or to resume
```

It checks the environment and the trained models, runs `pytest` and the smoke suite, records
the hardware in `environment.txt` (Section 6 needs CPU, RAM and OS), runs the suite with one
retry pass over failed runs, then `summarize.py` and `analyze.py`, and packs the results into
`experiments/results/full_<timestamp>.tar.gz`. By default it uses the physical cores minus two, or
one worker per 2 GiB of available RAM if that is fewer. Settings are environment variables (`WORKERS`,
`MATRIX`, `EXPERIMENTS`, `TIMEOUT`, `THREADS`, `HEARTBEAT`, `PACK_JSON`, ...; see the script's header). Each run is
limited to one OpenMP/BLAS/Rayon thread by default, so parallel runs do not oversubscribe the
CPU and `schedule_latency` stays comparable; the simulated results are the same either way.

The steps below are what the script does, for running them by hand.

### 1. Environment

Use exactly the versions the results will be reported with (the paper's Section 6 lists
them, and every result row records them in `dependency_versions`):

```bash
git clone <repo> && cd Simulation_Quantum_Scheduling
conda create -n scquan python=3.12 -y && conda activate scquan
pip install -r requirements.txt && pip install -e .     # pinned versions (Qiskit 2.3.1)
python -c "import qiskit, qiskit_aer; print(qiskit.__version__, qiskit_aer.__version__)"
pytest tests                          # about 1-2 minutes; must pass before any long run
python experiments/run/run_experiments.py --suite smoke --workers 4
```

Keep the git tree clean (commit first): each row records `git_commit`, marked `-dirty`
when the source has local changes.

### 2. Plan

```bash
python experiments/run/run_experiments.py --suite full --dry-run
python experiments/run/run_experiments.py --suite full --dry-run --experiment rq3_scaling
```

Sizing:

- **Workers.** Each run is one process using one core most of the time (Aer and the
  transpiler use a few threads in bursts). Use `--workers` about equal to the number of
  physical cores, minus one or two.
- **Memory.** Most runs need under 1 GB. The heaviest are S4 (cut parents up to 10 qubits:
  reconstruction is O(4^n)) and `rq3_scaling` with 64 jobs (QGroup's MILP). Budget 2-3 GB
  per worker.
- **Time.** Wall time per run, measured on the development laptop (Ryzen 5 5600H, 4
  runs in parallel, seed 1) for the first 19 algorithms:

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
  - MILQ uses most of its MILP time limit at 64 jobs (180 s of latency), and can hit the
    full 300 s limit on 8 `qftentangled` jobs (S2, seed 1: 300 s; seed 2: 3.5 s).

  - Greedy and Random run as fast as FFD. NoTaDS cuts every circuit and runs the pieces
    one at a time, so its runs take 2-3x FFD's (S2 GHZ about 40 s; 64 jobs on m6 187 s,
    7 s of it ILP latency); it was measured after the table above.

  - Wire cuts (half of `rq5_policies`) make the algorithms that cut every circuit about
    5x slower to execute (8 subexperiments and overhead 16 per wire against 6 and 9 per
    CNOT).

  Extrapolated from these runs, the whole `full` suite takes roughly 400-470 core-hours,
  about 14-16 hours on 30 workers (most baseline policies run about as fast as FFD; CutOnly
  cuts every circuit, like CutAndShoot). About a third of that is `rq1_rq2_rq4`'s S4 DJ block.
- **Timeout.** 1800 s per run (`--timeout` overrides). A run that times out is recorded
  as FAILED with reason `timeout` and is retried on the next invocation; if it still times
  out, the analysis ranks it last on every metric (see step 5).

### 3. Run

Run detached, so a dropped SSH session does not stop it:

```bash
nohup python experiments/run/run_experiments.py --suite full --workers 30 > full.log 2>&1 &
tail -f full.log
```

or one experiment at a time:

```bash
python experiments/run/run_experiments.py --suite full --workers 30 --experiment rq1_rq2_rq4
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
python experiments/run/run_experiments.py --suite full --workers 30
```

**Progress on screen.** Each finished run prints one line: time, count and percentage,
status, wall time, `run_id` and its key results (or the error):

```
14:05:12 [ 1234/44800   2.8%] OK        12.3s  rq1_rq2_rq4__S1__ghz__base__s3__FFD  | makespan 0.5253s  fidelity 0.898  jobs ok 4/4  latency 0.0496s
```

Every `--heartbeat` seconds (default 60, `0` turns it off) a block shows that the suite
is alive even when no run finishes for minutes (S4 DJ runs take 5-10 min each): runs done
and failed, runs in progress, throughput and ETA over the last 10 minutes, progress per
experiment, the longest runs in progress (flagged past half the timeout), CPU load and
available RAM (with a warning below 10%). A line marks the end of each experiment, and the
end of the suite prints the failures grouped by algorithm and reason and the slowest runs.

**Resuming.** Re-run the same command. Runs already in `runs.csv` with status SUCCESS are
skipped; FAILED ones are retried (`--no-retry` to skip them too). The summarizer keeps the
last attempt of each run.

### 4. Output

`experiments/results/<suite>/` (gitignored; pass `--out DIR` to change it):

| Path | Content |
|---|---|
| `runs.csv` | One row per run: experiment coordinates (`run_id`, `experiment`, `scenario`, `benchmark`, `factors`, ...) followed by every column of `qsched-batch`'s CSV |
| `configs/<run_id>.yaml` | The exact SimulationConfig of the run; rerun one with `qsched-run -a <algo> -c <file>` |
| `json/<run_id>.json` | Full serialized result, including per-batch records |
| `logs/<run_id>.log` | Console output; read it for a FAILED run |
| `gantt/<run_id>.png` | Only with `--gantt` |
| `matrix.yaml` | Copy of the matrix the suite ran with |

Copy back `runs.csv` (and `json/` if per-batch detail is needed). The folder can be large
for `full`: `logs/` and `json/` grow to a few GB.

### 5. Summarize

```bash
python experiments/analysis/summarize.py experiments/results/full/runs.csv
```

writes next to `runs.csv`:

- `summary.csv`: per experiment x scenario x benchmark x factors x algorithm, the number of
  seeds and the mean, standard deviation and 95% confidence half-width of makespan,
  turnaround, waiting time, fidelity, utilization, cutting overhead, crosstalk exposure,
  scheduling latency, cutting time, setup time and success rate;
- `ranks.csv`: per group (`all`, the four `algorithm_groups` and the `analysis.extra_groups`),
  block and metric, the
  Friedman p-value across the group's algorithms and each algorithm's average rank
  (1 = best), the inputs to the critical-difference diagrams;
- `group_ranks.csv`: per group and metric, each algorithm's rank averaged over all blocks.

The groups come from the copy of `matrix.yaml` saved next to `runs.csv`, or from
`experiments/matrix.yaml` if that copy has none. `--matrix` overrides both.

Averages of time and fidelity only cover succeeded jobs, so read them with `success_rate`.
A run whose schedule lost jobs (failed or blocked, apart from PreSchedule's rejections,
which every algorithm shares) is *incomplete*: those averages and the makespan would
flatter it. `summarize.load` blanks its outcome metrics (makespan, turnaround, waiting,
fidelity, utilization, crosstalk exposure), so means cover complete runs only
(`summary.csv`'s `incomplete_runs` counts the others), and every Friedman/Nemenyi ranking
places it last on those metrics. Cost metrics (latency, cutting time, setup, cutting
overhead) keep their values. `wilcoxon.csv` leaves out an instance either side did not
complete and counts them in `A_incomplete` / `B_incomplete`.

A run that timed out is kept too (`summary.csv`'s `timed_out_runs`) and ranks last on
*every* metric: dropping its block would spare the slow algorithm and lose exactly the
hardest workloads. A run that crashed (`exit code ...`) is a bug to fix and rerun, so it
is left out and its block drops out of the rankings it belongs to.

### 6. Tests and figures

```bash
python experiments/analysis/analyze.py experiments/results/full/runs.csv
```

writes to `analysis/` next to `runs.csv`. The main experiment is the suite's first experiment
without `grid` or `vary` (`rq1_rq2_rq4`; `--experiment` overrides). Blocks are workload
instances (scenario x benchmark x seed).

| Output | Paper | Content |
|---|---|---|
| `cd.csv`, `cd/<group>__<metric>.pdf` | RQ1, RQ4 | Friedman p, average ranks and Nemenyi CD per group (including `analysis.extra_groups`) x benchmark (`all` = pooled) x metric; critical-difference diagrams |
| `nemenyi.csv` | RQ1 | Pairwise Nemenyi p-values (pooled over benchmarks) |
| `wilcoxon.csv` | RQ1, RQ2 | Planned pairs (`analysis.planned_pairs` in `matrix.yaml`): Wilcoxon signed-rank, Holm over the pairs of a metric, effect size r, wins/ties/losses; pooled and per benchmark |
| `spearman.csv` | RQ2 | Fidelity against utilization, crosstalk exposure, cutting overhead, makespan: pooled over runs, and within each workload instance |
| `pareto.csv`, `pareto_overall.pdf`, `pareto_panels.pdf` | RQ2 | Makespan-fidelity fronts: per-workload normalised overall, and per scenario x benchmark |
| `factor_effects.csv`, `rank_stability.csv` | RQ2 (kappa), RQ5, transpiler level | Paired change against the default setting (kappa = 2, strict/greedy, optimization level 1) with Wilcoxon p; Kendall tau of the ranking against the default one |
| `factor_sensitivity.csv`, `factor_sensitivity_<experiment>.pdf` | same | `factor_effects` pooled over scenario x benchmark: per algorithm and setting, the relative change of the pooled means, signed `improvement` (> 0 better) and how many panels had p < alpha (uncorrected); heatmap of algorithms x settings per metric, blue better and red worse |
| `scaling.csv`, `scaling_slopes.csv`, `scaling_<metric>.pdf` | RQ3 | Means per n x cluster, log-log slope of latency in n, heatmaps |
| `gantt.pdf` | RQ1 | One workload (`analysis.gantt` in `matrix.yaml`) for a few algorithms, redrawn from `json/` |

Every figure is written as PDF (for LaTeX) and PNG.

## The trait matrix: which algorithm is good at what

S1-S4 differ in jobs, machines and widths at once, so they say who wins, not why.
`matrix_traits.yaml` has 16 cases; each changes **one** characteristic of a reference case, on
the same seeds, so a change of rank is the effect of that characteristic.

### Machines and circuits

Machines with the same topology, error level and shot delay behave alike, so one represents
its kind. The others only complete a cluster (a machine cannot appear twice in one: the
engine keys machines by name). Errors are medians over the machine's gates and qubits.

| Kind | Representative | 2q / readout error % | Completes the cluster |
|---|---|---|---|
| 5 qubits, medium error | Vigo | 0.8 / 2.3 | Valencia, Ourense |
| 5 qubits, low error | Santiago | 0.6 / 1.4 | |
| 5 qubits, high error | Quito | 3.6 / 4.4 | |
| 7 qubits, medium error | Nairobi | 0.8 / 2.2 | |
| 27 qubits, medium error | Sydney | 0.9 / 3.2 | Mumbai, Paris |
| 27 qubits, low error | Auckland | 0.8 / 0.8 | Algiers, Montreal |
| 27 qubits, low error, 100 us between shots (the others 250) | Kolkata | 0.8 / 1.0 | |

| Kind of circuit (at 5 qubits) | Representative | 2q gates / depth | Subexperiments to cut 7 qubits onto 5 (budget 216) |
|---|---|---|---|
| Shallow, sparse | `ghz` | 4 / 6 | 6 |
| Medium chain | `vqe_real_amp` | 12 / 13 | 216 |
| Medium, all-to-all | `qpeexact` | 10 / 13 | about 10^6 |
| Deep | `randomcircuit` | 49 / 71 | about 10^46 |
| Very deep | `grover` | 171 / 322 | about 10^373 |

### Cases

The algorithms differ mainly by one of four decisions (`analysis.decisions`): **pack** several
jobs on a machine, **balance** the load, **select** the machine by quality or speed, **split**
circuits or shots by choice. A case is useful when it makes one of them matter:

| Decision | Matters when | Cases |
|---|---|---|
| pack | there are free qubits, and packing costs fidelity | `narrow`, `wide`, `large`, `large_good`, `crosstalk` |
| balance | queues are long, or machines differ in speed | `few_jobs`, `many_jobs`, `uneven_speed` |
| select | machines differ, or circuits are deep enough for noise to dominate | `uneven_quality`, `uneven_sizes`, `circuit_*` |
| split | jobs do not fit, or can no longer be cut | `oversized`, `circuit_*` |

`analysis.cases` gives each case's reference, question and `expect`: a guess, made before any
run from how the algorithms work, of who moves up or down. `strengths.py` checks it.

**Batches stay within 18 qubits** (`limits.max_batch_qubits`). The engine simulates a batch
as one statevector, shot by shot, and the time doubles with each qubit: for ghz with 1024 shots
on one laptop thread, 33 s at 16 qubits and 2 minutes at 18 (scaled from 64 shots), so about
17 hours at 27. A timeout ranks last, so larger batches would make the best packers look
worst. That is why the 27-qubit clusters get 6 jobs of 2-3 qubits. Keep the bound when adding a
case; `tests/unit/test_traits_matrix.py` checks it.

### Running it

| Suite | Seeds | Runs | Purpose |
|---|---|---|---|
| `check` | 1 | 512 | Finds failures, measures the time |
| `quick` | 1-5 | 2560 | Trends; too few seeds for the tests to separate 32 algorithms |
| `traits` | 1-20 | 10240 | The result |

Commit and push first, then on the server:

```bash
SETUP=1 MATRIX=experiments/matrix_traits.yaml SUITE=check bash experiments/run/run_full.sh
cat experiments/results/matrix_traits/check/estimate.txt      # failures, hours for quick and traits
nohup env MATRIX=experiments/matrix_traits.yaml SUITE=traits bash experiments/run/run_full.sh > traits.out 2>&1 &
```

`quick` and `traits` start only after a `check` that finished without a failed run at the same
commit (`FORCE=1` overrides). The script also refuses to start with less than 20 GiB of free disk
(`MIN_DISK_GB`). Re-running a command resumes it. Results are in
`experiments/results/matrix_traits/<suite>/`; start with `strengths/strengths.md`.

### Reading the results

- Ranks are relative: when one group moves up, others move down without changing themselves.
- The cases do not show interactions between characteristics.
- All jobs arrive at t = 0 with 1024 shots.
- The learned algorithms were trained on 5-7 qubit machines, so the 27-qubit cases test how
  they generalise.
- `schedule_latency` is not comparable when runs share the CPU.

## Changing the matrix

Edit `matrix.yaml`; every key maps onto `SimulationConfig` (see `configs/default_batch.yaml`):

- `algorithm_groups`: the algorithms to run, split into the analysis groups (one group each);
- `analysis.extra_groups`: further analysis groups, which may overlap (members are group or
  algorithm names);
- `defaults`: only the settings that differ from `SimulationConfig`'s defaults (now
  `algorithm_params` and the timeout); every other setting, and the reference level that
  `analyze.py` compares a `vary` against, is `SimulationConfig`'s default;
- `machine_sets`, `scenarios`, `benchmarks` (`max_qubits: fit` caps jobs at the largest
  machine of the cluster);
- `scheduling.cut_type` (`gate` by default; `wire`, `auto`) can be varied like any other
  setting, e.g. `vary: {scheduling.cut_type: [gate, wire, auto]}`. It changes mandatory cuts
  and the algorithms that cut every circuit (FFD_v2, CutAndShoot, NoTaDS) only;
- `suites`: lists of experiments with `scenarios` (or a `grid` of `num_jobs` x `machines`),
  `benchmarks`, `seeds` (`"1-30"` or a list), optional `vary` (dotted config paths, all
  combinations) and optional `algorithms`.

Changing the matrix changes `run_id`s only where coordinates change, so finished runs are
reused. After editing, regenerate the dataset description with
`python experiments/dataset/describe_dataset.py`.
