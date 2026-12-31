# Experiments

Everything needed to produce the experimental results: one design whose every experiment
tests a hypothesis, a runner that computes its runs into one shared store, the analysis that
reads them, and a description of the dataset.

The work has two separate steps, each with its own configuration file:

| Step | Configuration | Scripts |
|---|---|---|
| 1. **Generate** (hours): simulate the runs the [store](#the-run-store) does not have yet | `generate.yaml` | `run/run_experiments.py` |
| 2. **Read** (minutes, no simulation): pick each experiment's runs out of the store, then tables, tests and figures | `analysis.yaml` | `run/collect.py`, `analysis/` |

On the machine that runs the experiments (details in [Running on a server](#running-on-a-server)):

```bash
SETUP=1 SUITE=check bash experiments/run/run_full.sh   # 1. every cell once, on a seed of its own
#                                                        2. read results/check/, revise the predictions in analysis.yaml, commit
bash experiments/run/run_full.sh                       # 3. the results
SUITE=latency bash experiments/run/run_full.sh         # 4. decision times, one run at a time
```

| File | Purpose |
|---|---|
| `generate.yaml` | What to simulate: algorithms, default settings, machine clusters, scenarios, circuit families, and the suites of sweeps |
| `analysis.yaml` | What to read and how to compare it: the experiments and their questions, the cases with their predictions, algorithm groups, planned pairs, Gantt workload |
| `run/run_experiments.py` | Expands a suite of `generate.yaml` into runs and computes the ones missing from the run store, one process per run |
| `run/run_store.py` | The run store: what identifies a run, reading and adding results (not run directly) |
| `run/collect.py` | Writes the `runs.csv` of `analysis.yaml`'s experiments from the store, one row per experiment that uses a run, and `study.yaml`, which the analysis scripts read |
| `run/run_one.py` | Runs one algorithm on one config (started by `run_experiments.py`) |
| `run/run_full.sh` | Runs a suite end to end on a server: environment check, tests, the suite with retries, collect, the analysis, archive |
| `run/estimate_time.py` | Reads the runs of suite `check`: failures, time per case, hours the longer suites will take; `run_full.sh` uses it to refuse them without a clean check |
| `analysis/summarize.py` | Means, 95% confidence intervals, Friedman tests and average ranks, overall and per algorithm group |
| `analysis/analyze.py` | Statistical tests and figures: Nemenyi critical differences, Wilcoxon + Holm, Spearman, Pareto fronts, factor effects, scaling heatmaps, Gantt charts |
| `analysis/strengths.py` | The cases: ranking and mechanisms of each, the predictions tested, the composite scenarios against what the cases predict |
| `analysis/stability.py` | How far each assumption of RQ4 moves the ranking: a figure from the results of suites `full` and `costs` |
| `analysis/scenario_tables.py` | The paper's appendix of results per scenario: every algorithm on each of them, as LaTeX tables |
| `analysis/analysis_stats.py`, `analysis_plots.py`, `mechanisms.py`, `generalise.py` | What `analyze.py` and `strengths.py` call (not run directly) |
| `analysis/placement.py` | What choosing the qubits is worth: each algorithm that does it against itself without (`placement.csv`) |
| `train/` | Training scripts for the two learned algorithms, and the workloads they train on (see `train/README.md`) |
| `dataset/describe_dataset.py` | Regenerates `dataset/DATASET.md`: machines, circuit families, scenarios |
| `dataset/DATASET.md` | Generated description of the dataset (do not edit by hand) |
| `tools/compare_runs.py` | Checks that a refactor left the JSON results of two directories unchanged (see `CONTRIBUTING.md`) |
| `tools/drop_algorithms.py` | Copies a collected folder without some algorithms, to see which conclusions depend on them; or a run store, to run only those again |
| `results/` | The run store (`store/`) and one folder of tables per suite (gitignored) |

## The design

Each experiment goes from **theory** to a **prediction written down beforehand** to **data** to a
**verdict**. The theory is how the simulated system works:

- **Makespan counts batches.** A batch takes shots x (circuit + 250 us reset), and a shallow circuit
  takes about 10 us, so the makespan is about 0.26 s (1024 shots) per batch of the busiest machine.
  Packing several jobs in a batch pays only where they fit on a machine together.
- **Packing costs fidelity.** The errors of gates that run side by side are multiplied by kappa.
- **Choosing a machine pays only where machines differ**, and more for circuits with more gates.
- **Cutting multiplies work.** Each cut CNOT multiplies the circuits to run by 6 and the sampling overhead by 9.

| Part | Hypothesis | Experiments | Design | Runs |
|---|---|---|---|---|
| **A** Mechanisms | Packing, balancing, selecting and splitting each pay under one condition | `mechanisms`, `circuits` | 11 scenarios with ghz, 4 circuit families on `base`, 20 seeds | 8400 |
| **B** Crosstalk | Only algorithms that share a machine lose fidelity as kappa, the model's one assumed parameter, grows | `crosstalk` | kappa {1, 3, 5} x {`narrow`, `large`}, 20 seeds | 3360 |
| **C** Policies | Backfill acts only on algorithms that leave the batches to the engine; the cut sizes and type act only where jobs must be cut | `backfill`, `cutting` | backfill x `many_jobs`; {greedy, half} x {gate, wire} x `oversized` x {ghz, dj}, 20 seeds | 4480 |
| **D** Scale | Scheduling is strongly NP-hard: the optimisers' decision time grows faster than the heuristics'. The makespans of the algorithms that pack get closer as jobs per machine grow; those that choose a machine by quality alone stay up to m times slower | `scaling` | n {4, 8, 16, 32, 64} x m {2, 3, 4, 6}, machines of one kind, no cuts, 10 seeds | 5600 |
| **E** Composite | The conclusions of A-C hold when the mechanisms act together | `composite` | `mixed`, `mixed_queue`, `mixed_cut` x {ghz, dj, qftentangled, grover}, 30 seeds | 10080 |
| **F** Cut budget | A larger budget costs the algorithms that cut without weighing it, and no one else | `cut_budget` | 1296 against 216 subexperiments, `mixed` x grover, 20 seeds | 560 |
| **G** Compiler | The level changes the fidelity of shallow and deep circuits, so algorithms close in fidelity change rank; the makespan ranking stays, since a batch's time is mostly the reset between shots | `transpiler` | levels {0, 3} against 1, `mixed` x {ghz, grover}, 20 seeds | 2240 |
| **H** Interaction | B and C's effects keep their direction on E's workloads | `crosstalk_mixed`, `backfill_mixed` | kappa {1, 5} x `mixed`; backfill x `mixed_queue`; x {ghz, dj}, 30 seeds | 5040 |

The hypotheses of D and G were revised after suite `check` (seed 1001, not an evaluation seed) and
before suite `full`.

Suite `costs` adds two parts that change what A-H assume about a batch and a cut:

| Part | Hypothesis | Experiments | Design | New runs |
|---|---|---|---|---|
| **I** Batch costs | With shot counts 16 times apart, packing gains less (the longer partner goes on alone) and balancing by estimated time starts to pay. A fixed 1.8 s per batch leaves packing's *relative* gain as it is, takes away that of splitting shots, and makes cutting by choice relatively cheaper | `job_shots`, `batch_overhead`, `composite_costs` | shots {256, 1024, 4096} and overhead 1.8 s, each alone on `narrow` and `many_jobs` x ghz, 20 seeds; both together on E's 12 cells, 10 seeds | 5600 |
| **J** Cut shots | With the shots its variance needs (ζ times as many, the sum of the squared QPD coefficients: 1.5 per cut CNOT), a cut takes proportionally longer and loses less fidelity, but not enough for cutting by choice to beat the whole circuit | `cut_shots`, `cut_shots_by_choice`, `composite_cut_shots` | `gamma` against `job` on `oversized` x {ghz, dj} and `base` x {ghz, vqe_real_amp}, 20 seeds; on E's 12 cells, 10 seeds | 5600 |

I and J were designed after `full` had been read; their predictions (`suite_cases.costs` in
`analysis.yaml`) are fixed before their own runs and corrected for multiple tests among
themselves. Like B's, some check the model rather than test a theory: gamma shots take proportionally
longer, and an algorithm that keeps its schedule pays the overhead once per batch it had. Open are the
fidelity, the unequal shots, and the rankings on E's workloads. 1.8 s is the time QGroup's paper measured for a change of workload on IBM Kyoto and Osaka.

Suite `placement` (3880 runs, 1600 of them in `full`) is an ablation, added on 2026-12-27 after `full`
had been read, when NoTaDS, QOS, ResourceAware and QuCloudPlus started to choose their jobs' qubits as
their papers do (`docs/algorithms.md`, "Qubit placement"). It runs each of the four with its placement
and with Qiskit's: `placement` at transpiler levels 1 and 3 on `narrow` and `large` x ghz, 20 seeds,
and `placement_composite` on E's workloads, which the ranking comes from. Expected of `placement`,
written before its runs:

- At level 1 placement raises the fidelity of all four, since Qiskit then takes the first qubits.
- At level 3 it no longer does for NoTaDS and QOS's single jobs, since Qiskit looks for the same
  least noisy layout, and it lowers QuCloudPlus's, whose allocation is greedy.
- On `narrow` (T-shaped machines) QOS stops bundling and ResourceAware shares less, so their
  makespan grows and their crosstalk falls, at both levels alike; on `large` it stays.

`placement_composite` was added after `placement` had been read and before its own runs. Expected:

- The fidelity gain is largest on ghz, whose chains need no SWAP on the first qubits, and smaller on
  the deeper families: there the first qubits need SWAPs, so Qiskit looks for better ones itself.
- QOS and ResourceAware trade makespan for less crosstalk as on `narrow`, since E's machines have
  5 qubits; NoTaDS and QuCloudPlus keep about the makespan they have without.

`placement_regions` asks what one of our choices decides: ResourceAware's paper reserves connected
qubits without saying which. By default a job gets the free region where its estimated fidelity is
highest; `region_choice: room` takes the one that leaves the largest connected set of free qubits. It has
no prediction: a trial of 130 runs came first, in which `room` had the shorter makespan and a
slightly lower fidelity. The default was fixed before the trial and stays.

A-H, all with 28 algorithms: 39760 runs. A-C change **one** characteristic at a time against a reference
case on the same seeds, so an effect has one cause. E's scenarios differ in jobs, machines and
widths at once: they say who wins, and A-C say why. The headline ranking comes from E alone,
whose 12 cells (3 scenarios x 4 families) are balanced; most of A is ghz, so adding it would
weigh that family too much.

### Scenarios

| Scenario | Jobs | Qubits | Machines | What it changes |
|---|---|---|---|---|
| `base` | 6 | 2-5 | 3 x 5 qubits, medium error | Reference |
| `narrow` | 6 | 2-3 | same | Two jobs fit on a machine |
| `wide` | 6 | 4-5 | same | No two jobs do |
| `oversized` | 6 | 6-7 | same | Every job must be cut |
| `few_jobs` / `many_jobs` | 3 / 24 | 2-5 | same | No queue / long queues |
| `uneven_quality` | 6 | 2-5 | 5 qubits: low, medium, high error | The choice of machine matters |
| `uneven_sizes` | 6 | 2-3 | 5, 7, 27 qubits | One machine holds every job (against `narrow`) |
| `large` | 6 | 2-3 | 3 x 27 qubits, medium error | Every machine does (against `narrow`) |
| `large_good` | 6 | 2-3 | 3 x 27 qubits, low error | Better machines (against `large`) |
| `uneven_speed` | 6 | 2-3 | 27 qubits; one waits 100 instead of 250 us between shots | Speed differs (against `large_good`) |
| `mixed` | 8 | 2-7 | Belem, Bogota, Manila (5 qubits) | Uneven quality, a third of the jobs cut |
| `mixed_queue` | 24 | 2-6 | same | The same with long queues |
| `mixed_cut` | 12 | 4-10 | the same + Jakarta (7 qubits) | Wide jobs, 43% cut, uneven sizes |

Machines of the same topology, error level and shot delay behave alike, so A-D use one
representative per kind and complete the cluster with others of it (the engine keys machines by
name, so one cannot appear twice). `dataset/DATASET.md` has the calibration figures.

| Circuit (at 5 qubits) | Kind | 2q gates / depth | Subexperiments to cut 7 qubits onto 5 |
|---|---|---|---|
| `ghz` | shallow, a chain | 4 / 6 | 6 |
| `dj` | shallow, a star around the ancilla | see `DATASET.md` | 6^2 = 36; in halves 6^3 |
| `vqe_real_amp` | medium, a chain | 12 / 13 | 216 |
| `qpeexact` | medium, all-to-all | 10 / 13 | about 10^6 |
| `randomcircuit` | deep | 49 / 71 | about 10^46 |
| `grover` | very deep | 171 / 322 | about 10^373 |
| `qftentangled` | all-to-all, QFT on a GHZ state | see `DATASET.md` | over the budget |

`qftentangled` replaces plain `qft`, whose output on |0...0> is exactly uniform, so its fidelity is
the same for every algorithm (Hellinger fidelity against the uniform distribution: 1.0 for `qft`,
about 0.81 for `qftentangled`). `qftentangled` is capped at the largest machine and `grover` at 5
qubits, since any cut of them exceeds the budget and the job would be rejected.

**Batches stay within 18 qubits** (`limits.max_batch_qubits`). The engine simulates a batch as one
statevector, shot by shot, and the time doubles with each qubit: for ghz with 1024 shots on one
laptop thread, 33 s at 16 qubits and 2 minutes at 18, so about 17 hours at 27. A timeout ranks
last, so larger batches would make the best packers look worst. That is why the 27-qubit
clusters get 6 jobs of 2-3 qubits. A test checks the bound.

### Cases and predictions

The algorithms differ mainly by one of four decisions (`decisions` in `analysis.yaml`): **pack** several
jobs on a machine, **balance** the load, **select** the machine by quality or speed, **split**
circuits or shots by choice. `cases` lists the 29 cells of A-C, each with its `reference`, its
question and its predictions:

```yaml
- name: large
  scenario: large
  benchmark: ghz
  reference: narrow
  question: "27 qubits, the whole workload fits on one machine: what does packing gain and cost?"
  expect:
    - {who: [pack], metric: makespan, direction: better, through: {jobs_per_batch: up}}
```

`through` names the cause: the **mechanism**, measured from the stored batches, that has to
change too.

| Mechanism | Explains |
|---|---|
| `jobs_per_batch` | a makespan gained by packing |
| `busiest_batches` | a makespan changed by balance and queues |
| `load_imbalance` | a makespan changed by balance when batches differ in length |
| `batch_shots` | time and fidelity changed by the shots of a cut |
| `crosstalk_exposure` | fidelity lost by packing |
| `best_machine_share`, `used_error` | fidelity gained by choosing machines |
| `gates_per_job` | what a deeper circuit leaves to gain or lose |
| `cutting_overhead` | a makespan lost by cutting |

How `strengths.py` tests a prediction:

1. **Per seed, how far is the algorithm from `RoundRobin` on the same workload?** Two cases with
   different workloads compare only through that: 24 jobs take longer than 6 for everyone.
   `RoundRobin` ignores every characteristic and runs one job at a time. Makespan is taken as
   a ratio, fidelity as a difference. A case that only changes a setting has the same workloads
   as its reference, so there each algorithm is compared with itself, unless the case has
   `relative: true`: a fixed time per batch slows everyone down, so only the distance to
   `RoundRobin` says who loses by it.
2. **Mean over the algorithms of `who`**, then the change from the reference case, seed by seed.
3. **Wilcoxon signed-rank test** over the seeds, for the outcome and for the mechanism, Holm over
   all tests. `same` is a mean change below the quantity's `flat` threshold (`mechanisms.py`).

| Verdict | Outcome as predicted | Mechanism as predicted |
|---|---|---|
| `confirmed` | yes | yes |
| `right outcome, other cause` | yes | no |
| `no effect shown` | no significant change | any |
| `contradicted` | significant change the other way, or one where none was predicted | any |
| `too few seeds` | fewer than 6 seeds, so no test can reach 0.05 | |

**The predictions are fixed before the results exist.** Suite `check` runs on seed 1001, which no
result uses, so they may be revised after reading it. `run_full.sh` refuses `full` while
`analysis.yaml` has uncommitted changes, so the commit of the run shows what was predicted. A
change made after seeing `full` is a post-hoc analysis: report it as one.

### From the cases to general statements

- **`composites`**: each scenario of E lists the cases whose mechanisms it combines. The mean ranking of
  those cases predicts the scenario's; Kendall's tau says how well (`validation.csv`).
- **Variation inside E**: how much of the ranking belongs to the algorithm and how much moves with the
  scenario or the circuit family, and how alike the rankings of two scenarios or two families are
  (`variation.csv`). Added after the results had been read; descriptive.
- **Moderators**: each algorithm's gain over `RoundRobin`, regressed over the cells of A and E on the
  qubit load, the share of job pairs that fit on one machine and the share of jobs that must be
  cut (`moderators.csv`). Exploratory: the cells were chosen, not sampled.

### What the design cannot say

- `uneven_quality`, `uneven_sizes` and `large*` use real machines, so another machine also brings
  another topology and readout error.
- The learned algorithms were trained on other workloads (`train/README.md`): most of A lies
  outside their training distribution.
- A mechanism that moves as predicted supports an explanation; it does not prove it.
- Interactions are measured only for the pairs of H.
- A workload has one circuit family and all jobs arrive at t = 0. They take 1024 shots, except in part I.

## The run store

`results/store/` keeps every simulated run once. A run is identified by what it computes: its
algorithm and its whole `SimulationConfig`, defaults filled in (`run_store.py::run_key`), not
the experiment that asked for it. An experiment is a selection of runs, and a run may be in
several. For example `oversized` with ghz and every setting at its default is in `mechanisms` and is
the greedy/gate cell of `cutting`: it is simulated once and `collect.py` gives each of them a row
with its own `run_id` and `factors`. `collect.py` refuses an experiment that needs a run no
sweep of the suite generates.

After a change in `analysis.yaml`, run `collect.py` and the analysis again; nothing is simulated.

Two rules keep the results comparable:

- **One code version.** `run_experiments.py` refuses to reuse runs computed by another commit;
  `--other-commits rerun` computes them again, `--other-commits reuse` accepts them (the change
  does not affect results, such as a documentation commit). `collect.py` refuses to mix commits
  unless given `--mixed-commits`. `full` and `check` share no run, so committing `analysis.yaml`
  between them causes no conflict.
- **One machine and one `--workers` value** where wall-clock timings (`schedule_latency`,
  `cutting_time`, `setup_time`) matter: they depend on both. Each row records `host` and
  `workers`, and `collect.py` warns if they differ. Suite `latency` has a store of its own for this reason.

Only one `run_experiments.py` can write to a store at a time.

## The algorithms

`generate.yaml` lists the 28 `algorithms` every sweep runs, unless it lists its own.
`analysis.yaml` splits them into `algorithm_groups`:

| Group | Algorithms | Why grouped |
|---|---|---|
| `ours` | FFD, FFD_v2, Adaptive_FFD, LPT | This repository's own heuristics |
| `baseline_policies` | Greedy, Random, RoundRobin, ParallelRoundRobin, BestFidelity, SEF, FDF, QuCloudPlus, Vanilla, CutOnly, ShotwiseOnly | The simple policies the papers compare against (`planned_pairs` tests each paper against its own) |
| `reimplemented` | QGroup, QuFlex, MILQ, SCIM_MILQ_Meta, SCIM_MILQ_RL, QCOEM, ResourceAware, FidelityGNN, NoTaDS, Qonductor, QOS, MTMB, QCRAFT_Shotwise | Papers that solve this problem: a batch, or a window of waiting jobs, on a heterogeneous cluster of independent QPUs |

The groups say how well an algorithm's paper fits the problem, not how well it performs.
A paper's algorithm is included only if one call of its scheduler places a set of jobs, a batch or a
window, on the machines. Two post-hoc changes, made after `full` had been read and to be reported as
such, removed the algorithms that do not:

- on 2026-12-25, four online schedulers whose papers place each job alone as it arrives (Ravi, Appel,
  DRLQ, QFOR);
- on 2026-12-31, `CutAndShoot` and `FitCut`, whose papers spread the pieces and shot shares of one
  circuit. How several circuits share the machines was this repository's extension, so their results
  could not be credited to the papers. Their code and tests stay, and so do `Vanilla`, `CutOnly` and
  `ShotwiseOnly`, Cut&Shoot's baselines, as reference policies.

The run store may still hold their runs; `collect.py` ignores them. `MTMB` and `QCRAFT_Shotwise`, two papers of the
same scope that the first list had missed, joined it on 2026-12-30, after the predictions had been
tested. They are ranked and compared like the others, but `unpredicted` in `analysis.yaml` keeps them
out of the predictions (`pack` and `all` there mean the other 26). Those stay the ones committed before
the runs, except that each removed algorithm left the `who` of its predictions.
`collect.py` refuses groups that miss an algorithm or have it twice.

### Leaving algorithms out

To see which conclusions depend on some algorithms, analyse the runs without them (post-hoc, nothing
is simulated). The paper does this for `Vanilla`, `CutOnly` and `ShotwiseOnly`, which are here only as
Cut&Shoot's baselines:

```bash
python experiments/tools/drop_algorithms.py experiments/results/full OUT_DIR Vanilla CutOnly ShotwiseOnly
python experiments/analysis/summarize.py OUT_DIR/runs.csv    # then analyze.py and strengths.py
```

`extra_groups` adds groups that are ranked the same way but may overlap the
partition; a member is a group or an algorithm name. There is one:
`ours_vs_reimplemented` = `ours` + `reimplemented`, which ranks this repository's heuristics
against the papers that solve the same problem in one critical-difference diagram.

`decisions` is another partition, by what an algorithm mainly does (see
[Cases and predictions](#cases-and-predictions)); `strengths.md` reports the jobs per batch and the
cutting overhead each one really has, to check it.

The two learned algorithms need their trained models in `checkpoints/`:
- FidelityGNN runs with `algorithm_params.FidelityGNN.predictor: gnn`, set in `defaults.scheduling`
  (the one scheduling setting where `generate.yaml` differs from `SimulationConfig`'s defaults);
- SCIM_MILQ_RL always needs a model.

The models are committed with the code. To retrain them, see `train/README.md`. Training uses workload seeds 10000 and up, never an evaluation seed. Each run reports model loading as `setup_time`, kept out of `schedule_latency`.

## Suites

| Suite | Content | Runs |
|---|---|---|
| `smoke` | `base` with ghz, seeds 1001-1002: does the pipeline work? | 56, about 1 minute on a laptop |
| `check` | Every cell of `full` once, on seed 1001: failures, time, do the conditions act as intended? | 2016 |
| `full` | The results | 39760 |
| `costs_check` | Every cell of `costs` once, on seed 1001 | 1400 |
| `costs` | Parts I and J. The runs at the default settings are runs of `full` and come from its store (`OTHER_COMMITS=reuse`) | 17920, 11200 of them new |
| `latency` | n {4, 8, 16, 32, 64} on three machines, seeds 1-5, **one run at a time** in a store of its own: the decision times of D | 700 |

A row of `full`'s `runs.csv` is a run as one experiment uses it, so there are more rows than runs.
`latency` is separate because decision times measured while other runs share the CPU are not
comparable: on a laptop with 6 workers they came out about twice the sequential ones. Take makespans
from `full` and decision times from `latency`.

MILQ's results depend on the CPU where its solver stops at its 300 s limit; `analyze.py` counts
those runs.

The cut budget (`scheduling.max_subexperiments`) is 6 subexperiments per cut CNOT: 216 allows 3,
1296 allows 4 (`docs/algorithms.md`, Budget). Only grover in `mixed` is run with both, because on these
machines no algorithm's cuts of the other families change.

Levels 1-3 of the transpiler run `VF2PostLayout`, whose ties can flip between processes (Known gotchas
in `docs/architecture.md`); level 0 does not. A difference of the size of those flips (under
0.01 % of makespan, about 0.001 fidelity) is not an effect.

## Running on a laptop

```bash
conda activate scquan
python experiments/run/run_experiments.py --suite smoke --workers 4
python experiments/run/collect.py --suite smoke
python experiments/analysis/summarize.py experiments/results/smoke/runs.csv
```

`--sweep crosstalk` (repeatable) computes a part of a suite, here of `check` or `full`.

## Running on a server

### Quick path: `run_full.sh`

Commit and push first (the script refuses uncommitted changes to code, `generate.yaml` or models, and
before `full` to `analysis.yaml`), then on the server:

```bash
git clone <repo> && cd Simulation_Quantum_Scheduling
SETUP=1 SUITE=check bash experiments/run/run_full.sh           # SETUP=1 creates the conda env
```

Then read, in `experiments/results/check/`:

- `estimate.txt`: failed runs, time per case, hours the other suites will take;
- `strengths/strengths.md`, section "What the algorithms do": do the conditions act as intended, and is
  every algorithm under the right decision?
- `strengths/predictions.csv`: with one seed there is no test, only the direction of each change.

Fix failures (and run `check` again), revise the predictions in `analysis.yaml`, commit, then:

```bash
nohup bash experiments/run/run_full.sh > run_full.out 2>&1 &   # SUITE=full
SUITE=latency bash experiments/run/run_full.sh                 # afterwards, with nothing else running
```

When only some algorithms changed since `full`, the others' runs can be kept: copy the store without
the changed ones, then run every suite in the copy (as done for the four that place qubits).

```bash
python experiments/tools/drop_algorithms.py experiments/results/store experiments/results/store_placement \
    NoTaDS QOS ResourceAware QuCloudPlus
export STORE=experiments/results/store_placement OTHER_COMMITS=reuse
SUITE=check OUT=experiments/results/check_placement bash experiments/run/run_full.sh
SUITE=full OUT=experiments/results/full_placement bash experiments/run/run_full.sh
SUITE=placement bash experiments/run/run_full.sh
SUITE=latency STORE=experiments/results/store_latency_placement CHECK_STORE=experiments/results/store_placement \
    OUT=experiments/results/latency_placement bash experiments/run/run_full.sh    # all algorithms, nothing else running
```

Suite `costs` goes the same way as `full`, in the store that has the current runs of `full`:

```bash
export STORE=experiments/results/store_placement OTHER_COMMITS=reuse
SUITE=costs_check OUT=experiments/results/costs_check_placement bash experiments/run/run_full.sh   # then commit the predictions
SUITE=costs bash experiments/run/run_full.sh
```

When a fix changes only some runs of the current store, `RERUN` names them by run id
(`SWEEP__SCENARIO__BENCHMARK__FACTORS__sSEED__ALGORITHM`); the rest is reused, and the last row of a
run counts. On 2026-12-30 the shots of `cut_shots: gamma` went from γ/ρ to ζ times the job's
(`docs/architecture.md`, "Cut jobs"). Only cuts of controlled phases change, so only the workloads of
part J with a 3-qubit QFT job, which are all of `mixed` and `mixed_queue` and none of `mixed_cut`:
560 runs. All 28 algorithms of that day are computed again, since some weigh the cuts they do not make.

```bash
STORE=experiments/results/store_placement OTHER_COMMITS=reuse SUITE=costs \
    RERUN='^composite_cut_shots__mixed(_queue)?__qftentangled__' \
    bash experiments/run/run_full.sh      # the plan must say "to run: 560"
```

Not in `results/store`: its runs of the four algorithms above are from before they placed qubits and
have the same run keys, so `OTHER_COMMITS=reuse` would take them without a warning. If `full` was run
from scratch with the current code, its store is the right one and `STORE` can be left out.

`full` and `latency` start only if the check has no failed run and was computed by the same code,
settings, models and `generate.yaml` (`FORCE=1` overrides). `full` also asks for 20 GiB of free disk
(`MIN_DISK_GB`). Re-running a command resumes it.

The script checks the environment and the trained models, runs `pytest` (and before `check` the smoke
suite), records the hardware in `environment.txt`, runs the suite with one retry pass over failed
runs, then `collect.py`, `summarize.py`, `analyze.py` and `strengths.py`, and packs the results into
`experiments/results/<suite>_<timestamp>.tar.gz`. By default it uses the physical cores minus two, or
one worker per 2 GiB of available RAM if that is fewer. Settings are environment variables (`WORKERS`,
`STORE`, `OTHER_COMMITS`, `RERUN`, `SWEEPS`, `TIMEOUT`, `THREADS`, `HEARTBEAT`, `PACK_JSON`, ...; see the
script's header). Each run is limited to one OpenMP/BLAS/Rayon thread by default, so parallel runs do
not oversubscribe the CPU; the simulated results are the same either way.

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
python experiments/run/run_experiments.py --suite full --dry-run --sweep scaling
```

Sizing:

- **Workers.** Each run is one process using one core most of the time. Use `--workers` about equal to
  the number of physical cores, minus one or two.
- **Memory.** Measured peaks are 0.3-0.5 GB per run and about 1 GB for the learned algorithms, which
  load torch. Budget 2 GB per worker. The budget of 1296 was not measured.
- **Time.** `check` measures it: `estimate.txt` scales each cell's time to the seeds of `full`.
  On the development laptop (Ryzen 5 5600H, 5 workers, other work in parallel), the cells of A-C took
  2.2 core-hours per seed (928 runs), so about 45 for their 20 seeds. The longest runs were
  CutAndShoot (removed since) with `vqe_real_amp` on `base` (129 s) and ShotwiseOnly with dj on `oversized` (95 s).
  D-H were not measured as a whole; `mixed_cut` with dj is slow for every algorithm (FFD 13-265 s by
  seed), and grover with the budget of 1296 takes 2-7 minutes for the algorithms that cut.
- **Timeout.** 3600 s per run (`--timeout` overrides). A run that times out is recorded
  as FAILED with reason `timeout` and is retried on the next invocation; if it still times
  out, the analysis ranks it last on every metric (see step 5).

### 3. Run

Run detached, so a dropped SSH session does not stop it:

```bash
nohup python experiments/run/run_experiments.py --suite full --workers 30 > full.log 2>&1 &
tail -f full.log
```

or one sweep at a time:

```bash
python experiments/run/run_experiments.py --suite full --workers 30 --sweep composite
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
14:05:12 [ 1234/39760   3.1%] OK         1.8s  mechanisms__base__ghz__base__s3__FFD  | makespan 0.5253s  fidelity 0.898  jobs ok 4/4  latency 0.0496s
```

Every `--heartbeat` seconds (default 60, `0` turns it off) a block shows that the suite
is alive even when no run finishes for minutes (`mixed_cut` with dj can take several minutes a run): runs done
and failed, runs in progress, throughput and ETA over the last 10 minutes, progress per
sweep, the longest runs in progress (flagged past half the timeout), CPU load and
available RAM (with a warning below 10%). A line marks the end of each sweep, and the
end of the suite prints the failures grouped by algorithm and reason and the slowest runs.

A run that several sweeps ask for is shown, and counted, under the first of them.

**Resuming.** Re-run the same command. Runs already in the store with status SUCCESS are
skipped; FAILED ones are retried (`--no-retry` to skip them too). The last attempt of each
run counts.

A run whose engine lost jobs (a batch or a reconstruction failed, such as Aer failing a
circuit; PreSchedule's rejections don't count) is recorded as FAILED with reason
`lost N job(s): ...` and retried like a crash, so a simulator error is never ranked as the
algorithm's result. Runs stored as SUCCESS with lost jobs, before this rule, are pending again.

### 4. Output

The run store, `experiments/results/store/` (gitignored; `--store DIR` changes it). A
`<run_key>` is `<algorithm>__<hash of the config>`:

| Path | Content |
|---|---|
| `runs.csv` | One row per attempt of a run: `run_key`, every column of `qsched-batch`'s CSV, `wall_time_s`, `workers` and `host` |
| `configs/<run_key>.yaml` | The exact SimulationConfig of the run; rerun one with `qsched-run -a <algo> -c <file>` |
| `json/<run_key>.json` | Full serialized result, including per-batch records |
| `logs/<run_key>.log` | Console output; read it for a FAILED run |
| `gantt/<run_key>.png` | Only with `--gantt` |

`logs/` and `json/` grow to a few GB for `full`.

```bash
python experiments/run/collect.py --suite full
```

writes the suite's experiments to `experiments/results/<suite>/` (`--out DIR` changes it;
`--experiment scaling` reads only that one):

| Path | Content |
|---|---|
| `runs.csv` | One row per run of each experiment: its coordinates (`run_id`, `experiment`, `scenario`, `benchmark`, `factors`, ...), the `run_key` that finds its files in the store, and the store's columns |
| `study.yaml` | For the analysis scripts: the experiments and default settings of the rows, and the groups, pairs, ... of `analysis.yaml` |

It warns about runs not computed yet, so it also works on a suite in progress. Copy this
folder back; `run_full.sh` with `PACK_JSON=1` adds the JSON results of its runs.

### 5. Summarize

```bash
python experiments/analysis/summarize.py experiments/results/full/runs.csv
```

writes next to `runs.csv`:

- `summary.csv`: per experiment x scenario x benchmark x factors x algorithm, the number of
  seeds and the mean, standard deviation and 95% confidence half-width of makespan,
  turnaround, waiting time, fidelity, utilization, cutting overhead, crosstalk exposure,
  scheduling latency, cutting time, setup time and success rate;
- `ranks.csv`: per group (`all`, the three `algorithm_groups` and the `extra_groups`),
  block and metric, the
  Friedman p-value across the group's algorithms and each algorithm's average rank
  (1 = best), the inputs to the critical-difference diagrams;
- `group_ranks.csv`: per group and metric, each algorithm's rank averaged over all blocks.

The groups come from the `study.yaml` next to `runs.csv`.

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
python experiments/analysis/strengths.py experiments/results/full/runs.csv
```

`analyze.py` writes to `analysis/` next to `runs.csv`. The rankings and planned pairs come from the
first experiment without `grid` or `vary` (`composite`; `--experiment` overrides). Blocks are
workload instances (scenario x benchmark x seed).

| Output | Part | Content |
|---|---|---|
| `cd.csv`, `cd/<group>__<metric>.pdf` | E | Friedman p, average ranks and Nemenyi CD per group (including `extra_groups`) x benchmark (`all` = pooled) x metric; mean ranks with ±CD/2 bars (no overlap = significant difference) |
| `nemenyi.csv` | E | Pairwise Nemenyi p-values (pooled over benchmarks) |
| `wilcoxon.csv` | E | Planned pairs (`planned_pairs` in `analysis.yaml`): Wilcoxon signed-rank, Holm over the pairs of a metric, effect size r, wins/ties/losses; pooled and per benchmark |
| `spearman.csv` | E | Fidelity against utilization, crosstalk exposure, cutting overhead, makespan: pooled over runs, and within each workload instance |
| `proxies.csv` | all | Post-hoc (`proxies.py`): per block, Kendall tau between the order of the schedules by a proxy (error of the machines used, estimated success probability, crosstalk exposure, jobs per batch, utilization, batches on the busiest machine) and by the measured fidelity or makespan, signed so that > 0 is the direction the proxy is read in; per experiment, per scenario of an experiment (`scenario`) and pooled (`all`) |
| `pareto.csv`, `pareto.pdf`, `pareto_panels.pdf` | E | Makespan-fidelity fronts: overall, normalised per workload (`pareto.pdf`: every algorithm, and the region of the whole front enlarged; printed in the paper, copy it to `paper/figures/`), and per scenario x benchmark (`pareto_panels.pdf`) |
| `overall.csv`, `overall_rank.pdf` | E | One ranking on makespan and fidelity together (post-hoc): in each block, the share of the Pareto front's area (hypervolume) an algorithm covers alone, both objectives scaled from the block's worst (0) to its best (1); mean ranks with ±CD/2 bars, mean score overall and per scenario x benchmark |
| `factor_effects.csv`, `rank_stability.csv` | B, C, F, G, H | Paired change against the default setting with Wilcoxon p; Kendall tau of the ranking against the default one (1 = same order) |
| `factor_sensitivity.csv`, `factor_sensitivity_<experiment>.pdf` | same | `factor_effects` pooled over scenario x benchmark: per algorithm and setting, the relative change of the pooled means, signed `improvement` (> 0 better) and how many panels had p < alpha (uncorrected); heatmap of algorithms x settings per metric (makespan, fidelity, crosstalk exposure; not scheduling latency, which runs sharing the CPU cannot measure), blue better and red worse, each metric on its own colour scale of at least 1% |
| `scaling.csv`, `scaling_slopes.csv`, `scaling_<metric>.pdf` | D | Means per n x cluster, log-log slope of latency in n, heatmaps. Read the latency columns of suite `latency`, not of `full` |
| `decision_time.pdf` | suite `latency` | Median scheduling latency against n, log-log, coloured by kind of method; drawn only when every run of the grid had `workers` = 1 |
| `gantt.pdf` | E | One workload (`gantt` in `analysis.yaml`) for a few algorithms, redrawn from the store's `json/` (or a `json/` next to `runs.csv`) |

`strengths.py` writes to `strengths/`; start with `strengths.md`.

| Output | Part | Content |
|---|---|---|
| `predictions.csv` | A-C | Each prediction: the change of the outcome and of the mechanism, their corrected p, the verdict |
| `mechanisms.csv` | A-C | Per case and algorithm: jobs per batch, batches on the busiest machine, crosstalk exposure, error of the machines used, cutting overhead, and their change against the reference case |
| `strengths.csv`, `strengths.pdf` | A-C | Average rank, gap to the best and top group per case and metric, rank shift against the reference case; heatmap |
| `decision_ranks.pdf` | A | Mean rank of the algorithms of each decision (`decisions` in `analysis.yaml`) on the 15 cases of A, makespan and fidelity, with each case's leader, its rank and the size of the top group; printed in the paper (copy it to `paper/figures/`) |
| `composite.csv` | E | Each algorithm's rank over the 12 cells: mean, spread, best and worst cell |
| `validation.csv` | E | Kendall tau between each cell's ranking and the one its cases predict, and with the first case alone |
| `variation.csv` | E | How much the ranking depends on the scenario and on the circuit family: shares of the ranks' sum of squares, and Kendall tau between scenarios and between families (exploratory) |
| `moderators.csv` | A, E | The regression of the gain on workload features (exploratory) |

Ranks are relative: when one group moves up, others move down without changing themselves. Read
`mechanisms.csv` and `predictions.csv` for what an algorithm itself did.

`stability.py` draws the paper's figure of how far each assumption moves the ranking, from the
`rank_stability.csv` that `analyze.py` wrote for suites `full` (parts B, C, F-H) and `costs` (I, J), and
prints its rows, the numbers of the paper's table:

```bash
python experiments/analysis/stability.py experiments/results/full/runs.csv experiments/results/costs/runs.csv
```

It writes `rank_stability.pdf` to `analysis/` of the first suite; like `decision_ranks.pdf`, the paper
prints it, so copy it to `paper/figures/`.

`scenario_tables.py` writes the tables of the paper's appendix of results per scenario: the mean rank of
every algorithm on the 14 scenarios of parts A and E, then the values on each one. Run it again after the
results change; do not edit `paper/tables/scenarios.tex` by hand:

```bash
python experiments/analysis/scenario_tables.py experiments/results/full/runs.csv --out paper/tables/scenarios.tex
```

Every figure is written as PDF (for LaTeX) and PNG.

## Changing the experiments

**What is simulated**, in `generate.yaml`; every setting maps onto `SimulationConfig` (see
`configs/default_batch.yaml`):

- `algorithms`: the algorithms every sweep runs;
- `defaults`: only the settings that differ from `SimulationConfig`'s defaults, which are also the
  reference level a `vary` is compared against;
- `machine_sets`, `scenarios`, `benchmarks` (`max_qubits: fit` caps jobs at the largest
  machine of the cluster). FidelityGNN must be trained for every machine;
  a test checks it;
- `suites`: lists of sweeps with `scenarios` (or a `grid` of `num_jobs` x `machines`),
  `benchmarks`, `seeds` (`"1-30"` or a list), optional `vary` (dotted config paths, all
  combinations) and optional `algorithms`; or `{extends, seeds}`, another suite's sweeps on
  other seeds.

**What is read**, in `analysis.yaml`:

- `experiments`: per suite, selections of its runs, written like sweeps. A new one over runs the
  suite already has costs no simulation. A test checks that every sweep is read by one;
- `cases`: a new one differs from its `reference` in one characteristic and has predictions with a
  `through`; tests check both;
- `algorithm_groups` and `decisions` (a new algorithm must be in exactly one group of each),
  `extra_groups`, `planned_pairs`, `composites`, `gantt`; `unpredicted` lists the algorithms added
  after the predictions were tested.

A run is identified by its config, so finished runs are reused wherever a change leaves their
config the same. After editing `generate.yaml`, regenerate the dataset description with
`python experiments/dataset/describe_dataset.py`.
