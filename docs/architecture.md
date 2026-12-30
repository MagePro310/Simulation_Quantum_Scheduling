# Architecture

How a simulation runs, what the engine models, and the pitfalls worth knowing before
changing it. For the terms see [concepts.md](concepts.md); for the scheduling algorithms
themselves see [algorithms.md](algorithms.md).

> Paths such as `pipeline/execution/orchestrator.py` are relative to `src/qsched/`;
> paths that start with a top-level directory (`configs/`, `experiments/`, `checkpoints/`)
> are relative to the repository root.

## Pipeline

`pipeline/runner.py::run_pipeline` is the single path through the system. Both CLIs and
the batch worker call it:

1. **Input** (`pipeline/input/input_phase.py`): builds the circuits and machines.
   - Circuits come from `pipeline/input/benchmark_circuits.py::load_benchmark_circuit`: MQT
     Bench's INDEP level, further decomposed to standard 1- and 2-qubit gates, with
     `measure_all()` if unmeasured.
   - Don't use the ALG level: its composite gates (`qft`, `Oracle`, `Q`) can't be cut or
     simulated by Aer, and hide the real depth from duration estimates.
   - Machines come from `backends.py` (IBM fake backends).
2. **Schedule** (`pipeline/schedule/schedule_phase.py`): `PreSchedulePhase` cuts any
   circuit larger than the biggest machine, then the algorithm assigns machines and order.
   No circuits run here.
3. **Execution** (`pipeline/execution/orchestrator.py`): event loop on a virtual clock. It
   dispatches batches, runs them on Aer, reconstructs cut circuits, computes metrics, and
   draws the Gantt chart (unless `run_pipeline(draw_gantt=False)`: drawing it takes about
   10% of a run, and `analyze.py` can redraw it from the JSON's batches).

### Data objects

Three dataclasses in `core/job.py` carry a circuit through the phases; their docstrings
list which fields are always set and which only after cutting or shot splitting.

| Object | Made by | Holds |
| --- | --- | --- |
| `JobInfo` | InputPhase, cutting, shot splitting | the circuit, shots, arrival, priority, and links to parent / children / shards |
| `SchedulerJobInfo` | PreSchedulePhase, then the algorithm | a `JobInfo` (`.job_info`) plus `assigned_machine`, `dispatch_order`, `depends_on` and, from algorithms that place qubits, `initial_layout` |
| `ExecutionResult` | ExecutionPhase | a `JobInfo` (`.job_info`) plus status, counts, fidelity, start and end times |

A submitted circuit can be split by circuit cutting (`parent_job` / `children_jobs`), by
shot distribution (`shot_parent` / `shot_shards`), or both (always **cut first, then split
shots**), before being merged back into a single `ExecutionResult` under the original job
name:

```mermaid
flowchart LR
    R["Root JobInfo (InputPhase)"] -->|"Exceeds max QPU"| PS["PreSchedule Cut (children_jobs)"]
    R -->|"Fits a QPU"| ALG["Algorithm.execute()"]
    PS --> ALG
    ALG -->|"Optional cut"| CUT["Cut Subcircuits (parent_job set)"]
    ALG -->|"Shot split"| SHARD["Shot Shards (shot_parent set)"]
    ALG -->|"Whole job"| EXEC["Batch Execution (Aer + Crosstalk)"]
    CUT -->|"Optional shot split"| SHARD
    CUT --> EXEC
    SHARD --> EXEC
    EXEC -->|"Last shard completes"| SM["Shot Merge (assigned_machine='shot_merge')"]
    SM -->|"Subcircuit result"| CR["Cut Reconstruction (parent result)"]
    EXEC -->|"All subcircuits complete"| CR
```

**"Workload"** has two meanings. In `SimulationConfig.workload` and `experiments/` it is the
full set of submitted circuits. Inside `QGroup` and `QuFlex` it follows Orenstein &
Chaudhary's notation: one group of circuits running together on one QPU.

### Configuration

`SimulationConfig` (`core/simulation_config.py`) is the single source of truth.

- New parameters belong there and in `configs/default_batch.yaml`, not in CLI flags or globals.
- An algorithm's own constructor arguments go in `scheduling.algorithm_params.<Name>`;
  `run_pipeline` passes them when the algorithm is given by name.
- Without an explicit config, `configs/default_batch.yaml` is used.

### Algorithm code layout

- Schedulers live in `algorithms/{baselines,heuristics,optimizers,learned}/`.
- Paper algorithms that need calibration-based estimates share `algorithms/estimators.py`,
  which compiles exactly as the engine does. It also says which machines a job fits
  (`fits`, `fitting_machines`, from `MachineCharacteristic.usable_qubits`).
- Job order and queueing (`arrival_order`, `round_robin`, `queue_one_at_a_time`,
  `queue_batches`) are in `algorithms/common.py`. `queue_batches` gives the jobs of a batch
  one shared dispatch order; FFD and ParallelRoundRobin number their jobs one by one
  instead, which fixes the order a batch is composed in, so switching them to
  `queue_batches` would change their results.
- Placing a job's qubits on a device is in `algorithms/placement.py` (which algorithms do it and
  why: algorithms.md, "Qubit placement").
- `utils/circuits.py::NON_GATES` is the one list of operations that are not gates.
- The learned algorithms' networks, gym environments, datasets and training helpers live in
  `algorithms/learned/ml/`, imported lazily so other algorithms don't load torch.

### Learned algorithms and checkpoints

- FidelityGNN and SCIM_MILQ_RL take a `model_path` (default
  `checkpoints/<Name>/`, where the trained checkpoints are committed). Each directory's
  `train_config.json` says how it was made. Without a checkpoint SCIM_MILQ_RL raises
  `FileNotFoundError`.
- The configs and `experiments/generate.yaml` run FidelityGNN with
  `algorithm_params.FidelityGNN.predictor: gnn`.
- Training scripts live in `experiments/train/`: `fidelity_gnn.py`, `scim_milq_rl.py`. `--smoke` checks each
  pipeline in seconds; see that directory's README.
- They draw the workloads of `experiments/train/workloads.yaml` (`learned/ml/workloads.py`), with seeds 10000+
  (training) and 20000+ (validation). `check_disjoint` refuses a seed any suite of `generate.yaml`
  evaluates on.

## Execution model

### Virtual time

- Batch duration is shots × (transpiled circuit's estimated duration + the machine's
  `rep_delay`), via `utils/timing.py::shots_duration`, not wall clock.
- `rep_delay` (the wait between shots) is `MachineCharacteristic.rep_delay`: the backend's
  `default_rep_delay` (250 µs on the IBM fake backends, which dominates a shot of a small
  circuit) unless `execution.rep_delay` overrides it. Set it to 0 only to reproduce
  gate-time-only results. A joint cutting batch pays it for every shot of every
  subexperiment circuit.
- The qubit reset between shots is not added to that time. The backend data does not say
  whether `rep_delay` already covers it, and Vigo, Valencia and Ourense list no reset
  duration; the other 16 backends of the matrix list 0.8-7.3 µs, at most about 3% of a shot.
  A `reset` instruction inside a circuit does count, as part of the circuit's duration, and
  raises an error on a backend that lists no duration for it.
- `execution.batch_overhead` (default 0) is a fixed time added to every batch, once however
  many joint circuits it runs. No qubit counts as used during it (`qubit_time`), and
  `estimators.processing_time` includes it, so the algorithms that estimate times see it.
- Jobs may differ in shots: `workload.generator.shots` takes a list, from which the seed
  draws each job's count (a stream of its own, so the widths stay the same). A batch runs
  the fewest shots any of its jobs still needs; the others go on in the machine's next batch.
- Identical subexperiments are charged but not simulated again. Several QPD terms give a
  subcircuit the same circuit (a cut CNOT has 6 terms, 5 different circuits per side), so
  `batch_executor.py` compiles and simulates each different joint circuit once, with n x
  shots shots if it stands for n runs, and gives every run its own shots. Virtual time,
  qubit-time, crosstalk exposure and the sampling variance are those of running all of them
  (6^k per subcircuit): only the simulator's wall time drops. Two subcircuits in one batch
  rarely repeat a joint circuit, so little is saved there.
- `utils/timing.py::estimate_job_duration` (used by FFD and LPT) is different on purpose:
  depth × shots × `num_circuit_runs` (a cut subcircuit's subexperiment count, 6^k) on the
  untranspiled circuit, a relative value with no gate times or `rep_delay`. Schedulers see
  only pre-compilation information, so don't add `rep_delay` or transpiled durations to it.

### Execution follows the schedule

The engine adds no scheduling decisions: it keeps each job's machine, dispatch order and
dependencies, and only batches jobs the schedule lets run together. Multi-programming
comes from the algorithm's constraints, never from the engine overriding them.

- **Job states** (`core/job.py::JobStatus`, a `StrEnum`): `PENDING → RUNNING → SUCCEEDED |
  FAILED`. Jobs whose dependencies failed become `BLOCKED`. Batches use the same values.
- **Keys:** the `machines` dict is keyed by the backend's own name (`fake_belem`), not the
  config's class name (`FakeBelemV2`).

### Batches

- `JobDispatcher` picks jobs that fit the machine's remaining qubits; they run together as
  one composite circuit.
- A batch containing any cut subcircuit takes the joint-execution path in `BatchExecutor`;
  otherwise it takes the standard multi-programming path.
- A batch fails (its jobs become FAILED) only on a `QiskitError`: the transpiler, the
  circuit library or Aer refusing it. Any other exception is a bug and propagates: as a
  FAILED batch it would pass for a result, with the run's metrics averaged over the jobs
  that happened to survive (`experiments/analysis/summarize.py` ranks such runs last).
- Both paths compile with `circuit_composer.py::build_pass_manager` (the machine's
  `optimization_level`, from `execution.optimization_level`, 1 by default; ALAP scheduling
  so idle time becomes noisy delays). Keep them on that one function. The batch's layout
  (`BatchExecutor._initial_layout`) is the one the algorithm chose for its jobs
  (`SchedulerJobInfo.initial_layout`); if it chose none, it is the `LayoutStrategy`'s, which by
  default leaves it to Qiskit. A layout Qiskit is given is kept: `VF2PostLayout` then does not
  run. On the joint path uncut jobs run in the first circuit only, so the later, narrower
  circuits take the part of the layout that covers them (`compile_joint_circuits`). The algorithms' calibration estimates
  (`algorithms/estimators.py::compile_jobs`) go through it too, so they compile at the
  same level as the run they predict. Levels 1-3 run `VF2PostLayout` (see Known gotchas),
  except that level 1 keeps the trivial layout if it needs no SWAP; level 0 always keeps it.
- Batches compile and simulate in the calling process: `BatchExecutor.execute_batch` turns
  off Qiskit's process parallelism (`should_run_in_parallel.override(False)`). Given a list
  of circuits, Qiskit would fork workers, and a fork after torch (the learned algorithms)
  has started threads can deadlock. The transpiler seed is fixed, so the circuits are the
  same, and for batches this small one process is also faster.

### Cut jobs

- `scheduling.cut_shots` sets the shots of each QPD subexperiment: `job` (default) the job's
  own, `gamma` ζ times as many, which gives the reconstruction the uncut circuit's variance
  bound. ζ is the sum of the squared QPD coefficients, a product over the cuts: 1.5 per cut
  CNOT, 2 per cut wire, 1 + sin²(θ/2)/2 per controlled phase of angle θ. It equals γ/ρ only when
  all coefficients have the same size, and is larger otherwise (a 3-qubit `qftentangled` split
  (2, 1): γ/ρ = 0.76, ζ = 2.01); before 2026-12-30 the code used γ/ρ, so its `gamma` runs that
  cut a QFT have too few shots. `SchedulingCutterHelper` applies it to every cut, mandatory or
  by choice.
- When the last subcircuit finishes, `ReconstructionHandler` adds a new result under the
  parent's name. A parent's `execution_time` is the merged busy time of its subcircuits.
- `MetricsCalculator` counts only jobs with no parent, so a cut circuit counts once.
- Per-subcircuit fidelity is meaningless (it compares the same counts against themselves);
  only the parent's fidelity counts.
- A cut job with a failed or blocked subcircuit gets a parent result from
  `finalize_unreconstructed_parents`, so totals always add up to the submitted circuits.

### Shot shards

- `ShotDistributionHelper` (`pipeline/schedule/shots/`) splits a root job or a cut
  subcircuit into shard jobs (`JobInfo.shot_parent`), each assignable to its own machine.
- When the last shard succeeds, `ReconstructionHandler` merges counts and QPD results
  (`pipeline/execution/shot_merger.py`) into a result under the original name
  (`assigned_machine="shot_merge"`). A merged subcircuit then feeds cut reconstruction.
- Shards have no `parent_job` and metrics skip them. `finalize_unmerged_shards` runs before
  `finalize_unreconstructed_parents`.
- Cut first, then split: shards can't be cut or re-split. The orchestrator rejects a
  schedule containing a split job together with its shards, or missing a shard.

### Noise and crosstalk

- `pipeline/execution/crosstalk.py` adds Murali et al.'s conditional crosstalk on top of
  the backend noise model, on both batch paths. A two-qubit gate whose ALAP time interval
  overlaps a neighbouring one (disjoint pairs linked by a coupling edge) gets an extra
  depolarizing channel worth `(k-1) × ε_gate`, as a `Kraus` instruction.
- `k` is `execution.crosstalk_factor` (default 2.0, 1.0 = off), the one assumed parameter;
  ε comes from the backend target.
- Exposure (share of 2-qubit gate executions next to a simultaneous neighbour) is recorded
  per batch and as `crosstalk_exposure`, whatever `k`.
- Noisy runs must use `crosstalk.py::noisy_simulator` (statevector method). Aer 0.17
  rejects `QuantumError` instructions ("Kraus is empty", sometimes a segfault), and with
  density_matrix its SamplerV2 drops memory of some QPD registers. It is built once per
  backend object and shared by every batch (seeds go to each run), so never change the
  returned simulator's options.
- Aer's gate fusion fails on some large joint circuits with many crosstalk channels
  (`heevx call within eigensystem_hermitian`: it merges Kraus channels into a
  superoperator and splits it back with an eigensolver); Aer then reports `PARTIAL
  COMPLETED` with no shots for that circuit. Both batch paths then simulate the failed call
  again, same seed, on `noisy_simulator(backend, fusion=False)`, and log a warning. Calls
  that succeed never reach it, so their samples are as before (first seen on crosstalk /
  large / ghz at `crosstalk_factor` 3 and 5 on fake_sydney).
- The joint path uses Aer's `SamplerV2`, since qiskit-ibm-runtime's rejects non-ISA
  instructions.

### Ideal reference (fidelity)

- Every fidelity is measured against the exact distribution from
  `utils/ideal_distribution.py::ideal_counts` (statevector probabilities × shots, as float
  expected counts), computed from each job's own circuit, never sampled. Only circuits with
  mid-circuit measurement, reset or classical control fall back to a seeded Aer sample.
  The exact distribution is cached per circuit object (a job's batches and shards reuse
  it); the sampled fallback is not cached, since it depends on the seed.
- A cut parent is scored the same way. `CircuitReconstructor` reconstructs over every
  qubit, then projects onto the parent circuit's own measured clbits
  (`ideal_distribution.py::measurement_map` + `project_to_clbits`, marginalising unmeasured
  qubits such as DJ's ancilla) and compares with `ideal_counts(parent.circuit)`. The
  parent's `distribution_no_noise` is that ideal, `distribution_with_noise` the
  reconstruction, as unrounded expected counts (probability × shots) like the ideal side:
  rounding would zero every key when there are fewer shots than likely outcomes.
- `utils/fidelity.py` raises `ValueError` rather than scoring when either side is empty,
  `None`, sums to zero, or holds a negative, NaN or infinite count: a job that ran
  always has counts on both sides, so these are bugs upstream, not a fidelity of 0. A
  `QiskitError` inside a cut parent's reconstruction is caught by
  `ReconstructionHandler.reconstruct_parent_job` and marks only that parent `FAILED`
  (fidelity 0), as a batch does; any other exception there, or while scoring an uncut
  job or merging shot shards, is a bug and propagates.
- Count keys follow Qiskit's convention (clbit 0 rightmost) on both batch paths.
  `BatchExecutor.split_counts` must keep it, or counts of one job run on both paths
  (batches, shards) mix two bit orders.

### Seeding

- Every simulator run (Aer noisy, `SamplerV2`, the ideal fallback) takes its seed from
  `utils/seeding.py::derive_seed(execution.seed, <stream>)`: the batch id for batch runs,
  `("reconstruction", parent_name)` for the baseline.
- The same config and environment gives identical results, except where the transpiler's
  `VF2PostLayout` meets a tie (see Known gotchas), and different batches draw independent
  samples, which shot shards and multi-batch jobs rely on.
- Never pass `execution.seed` straight to a simulator; add a new stream for any new
  simulator call. The transpiler uses `execution.seed` directly, since it does not sample
  shots.

### Scheduling latency

- `schedule_latency` is the algorithm's wall time minus subexperiment generation
  (`SchedulingCutterHelper.cut_job`), with its console output held back during timing.
- Generation time, PreSchedule's included, goes to `cutting_time` (its own CSV column).
- An algorithm may define `prepare(machines)`, which `SchedulePhase` calls before the clock
  starts. The two learned algorithms load their model (and torch/SB3) there, and that
  time goes to `setup_time` (CSV column), not latency. Keep anything that depends on the
  jobs inside `execute`.

### Extension points

`ExecutionPhase` accepts an injected dispatcher, batch executor, layout strategy,
reconstruction handler, and reporter. To change one, subclass its default: `LayoutStrategy`
(`pipeline/execution/interfaces.py`, returns no layout so Qiskit chooses; asked only for batches
whose qubits the algorithm did not place) or `TimelineReporter`
(`pipeline/execution/timeline_reporter.py`, prints nothing; `ConsoleTimelineReporter` is the default).

## Batch runner and analysis

- `qsched-batch` writes `results/<timestamp>.csv`, one row per algorithm, and exits 1 if
  any algorithm fails.
- If `batch.auto_compare` is on, it then calls
  `analysis/report_generator.py::run_comparison`, which writes `comparison_report.md` and
  charts to `analysis_<timestamp>/` next to the CSV.
- Each row records `workload_fingerprint` (a hash of the actual jobs and machines),
  `dependency_versions`, `git_commit`, and `config_json`. `run_comparison` refuses rows
  from different setups unless called with `allow_incompatible=True`
  (`--allow-incompatible` in `qsched-compare`).
- To add a CSV column, update both `RESULT_HEADERS` and `build_result_row` in
  `cli/batch.py`, and make sure `utils/serialization.py::serialize_result` provides the
  value.

## Experiment matrix

`experiments/` holds the paper's experiments (see `experiments/README.md` for running
`full` on a server):

| File | Role |
| --- | --- |
| `generate.yaml` | what to simulate: 30 `algorithms`, scenarios, machine sets, circuit families, and the suites `smoke`, `check` (every cell of `full` once, on seed 1001), `full` and `latency`. Sweeps A-D change one characteristic at a time, E combines them, F-H vary the cut budget, the transpiler level, kappa and the queue policy on E's workloads. Batches stay within `limits.max_batch_qubits` (18): statevector time doubles per qubit, and a timeout ranks last |
| `analysis.yaml` | what to read: the `experiments` (selections of a suite's runs, each with its question), the `cases` with their predictions, `decisions` and `algorithm_groups` (every algorithm in one of each), the overlapping `extra_groups` (`ours_vs_reimplemented`), `planned_pairs`, `composites`, `gantt`, and `unpredicted` (algorithms added after the predictions were tested, left out of them). Committed before `full` runs |
| `run/run_experiments.py` | computes the runs missing from the run store: one process per run with a hard timeout, parallel `--workers`, resumes; refuses to reuse runs of another commit unless told (`--other-commits`) |
| `run/run_store.py` | the run store, shared by all suites (`latency` has its own): each run once, identified by algorithm + config with defaults filled in (`run_key`; `batch` and `execution.timeout` left out) |
| `run/collect.py` | writes the `runs.csv` of `analysis.yaml`'s experiments from the store, without simulating: one row per experiment that uses a run, with that experiment's coordinates; and `study.yaml`, which the analysis scripts read |
| `run/run_one.py` | one run; draws the Gantt chart only with `--gantt` (`run_experiments.py --gantt`), so experiment runs never touch `results/charts/` |
| `analysis/summarize.py` | means, 95% CIs, Friedman tests and average ranks overall and per group (`ranks.csv`, `group_ranks.csv`) |
| `analysis/analyze.py` | mean ranks with Nemenyi ±CD/2 bars, Wilcoxon + Holm on `planned_pairs`, Spearman, Pareto fronts, the overall makespan-fidelity ranking (hypervolume score), factor effects, scaling heatmaps, Gantt from the store's `json/`; writes `analysis/` |
| `analysis/strengths.py` | the cases: ranks and mechanisms of each (`mechanisms.py`), the predictions tested, the composite scenarios against what the cases predict and how much the ranking moves between them (`generalise.py`); writes `strengths/` |
| `analysis/stability.py` | the figure of how far each assumption (B, C, F-J) moves the ranking, from `analyze.py`'s `rank_stability.csv` of suites `full` and `costs` |
| `analysis/scenario_tables.py` | the paper's appendix of results per scenario (`paper/tables/scenarios.tex`): ranks and values of every algorithm on the scenarios of A and E, as LaTeX |
| `run/estimate_time.py` | failures of the `check` suite, hours the longer suites will take, and the gate `run_full.sh` puts before them |
| `run/run_full.sh` | server run end to end: checks, tests, the suite with retries, collect, the analysis, archive; `SUITE` selects what to run |
| `dataset/describe_dataset.py` | regenerates `dataset/DATASET.md` |
| `tools/compare_runs.py` | checks that a refactor left JSON results unchanged |
| `analysis/placement.py` | suite `placement`, or two collected folders of the same runs: the algorithms that place qubits against themselves without; writes `placement.csv` |
| `tools/drop_algorithms.py` | copies a collected `runs.csv` and `study.yaml` without some algorithms, to see which conclusions depend on them; or a run store, to run only those again |
| `train/` | training scripts of the learned algorithms, and `workloads.yaml`, the workloads they train on. Changing `generate.yaml` does not change them; a new machine there needs a FidelityGNN that knows it |

Runs go to `experiments/results/store/`. `collect.py` and the analysis write to
`experiments/results/<suite>/` (all gitignored by the `results/` rule).

## Known gotchas

- **Workload precedence:** explicit `workload.jobs` wins over `workload.generator`; the
  generator is used only when `jobs` is empty or absent.
- **`qsched-batch` runs each algorithm in a process of its own** (`cli/batch.py::_run_in_worker`,
  forked on Linux), killed when it outlasts `execution.timeout`. A timeout or a crash
  (Aer can segfault) becomes that algorithm's FAILED row and the next one starts fresh.
- **`cutting_policy: half` means equal-sized pieces**, not recursive halving: 12 qubits at
  capacity 5 gives `[4, 4, 4]` (`greedy` gives `[5, 5, 2]`).
  `SchedulingCutterHelper.calculate_cluster_sizes` is the only sizing code.
- **QGroup's callbacks need `bind(jobs, machines)`** before calling `qgroup()` directly
  (`execute` does it): the runtime and EPST estimates compile circuits for each machine,
  cached per job and per workload. Machines without a backend (unit tests) fall back to a
  depth proxy and EPST 1.
- **Dense circuits can't be cut.** QFT and Grover couple every qubit pair, so no assignment
  avoids many cuts (QFT6 split [5,1] needs 6^5 subexperiments).
  - The matrix uses `qftentangled` (QFT on a GHZ state), not `qft`: plain QFT's output on
    |0..0> is exactly uniform, so its fidelity is identical for every algorithm.
  - An oversized job over the cut budget is *rejected* by PreSchedule:
    `SchedulePhase.rejected`, passed to `ExecutionPhase.execute(rejected_jobs=...)`, gets a
    FAILED result with reason `uncuttable: ...` and counts in `rejected_jobs` (CSV column)
    as well as `failed_jobs`.
- **Some runs are not reproducible across processes.** `build_pass_manager` keeps Qiskit's
  `VF2PostLayout` (noise-aware layout refinement after routing) on purpose. When two
  layouts score exactly the same error (physical qubits used symmetrically), which one it
  picks depends on iteration order in the process, so it changes from one process to the
  next, even with the same code and a fixed `PYTHONHASHSEED`. The two layouts differ in gate
  durations and noise, so fidelity and batch duration change, and algorithms whose
  estimates compile the same way (`estimators.compile_jobs`, e.g. QGroup and QuFlex) can
  schedule differently. Seen with `FFD_v2`, `QGroup`, `QuFlex` and `SCIM_MILQ_Meta`, on
  runs with and without cuts; no algorithm is known to be exempt. Largest makespan
  difference seen with an unchanged schedule: 0.076% (`SCIM_MILQ_Meta`, 18 repeats of one run).
  Compare such cases by their set of outcomes, not by a single run.
- **Reconstruction needs all 2ⁿ Z strings** of the parent's n qubits (fast Walsh-Hadamard
  transforms, `circuit_reconstructor.py`), which limits how large a cut circuit can be.
- **Dependencies:** `requirements.txt` is a verified clean install (Qiskit 2.3.1:
  `pip check` clean, tests pass). The CSV's `dependency_versions` shows what any given
  result actually ran on.
