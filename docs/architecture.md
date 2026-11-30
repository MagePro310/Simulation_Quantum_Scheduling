# Architecture

How a simulation runs, what the engine models, and the pitfalls worth knowing before changing it.
For the scheduling algorithms themselves see [algorithms.md](algorithms.md).

> Paths such as `pipeline/execution/orchestrator.py` are relative to `src/qsched/`;
> paths that start with a top-level directory (`configs/`, `experiments/`, `checkpoints/`) are relative to the repository root.

## Pipeline

`src/qsched/pipeline/runner.py::run_pipeline` is the single path through the system. Both CLIs and the batch worker call it:

1. **Input** (`pipeline/input/input_phase.py`): builds circuits with `mqt.bench` and backends with `backends.py`. Circuits come from `pipeline/input/benchmark_circuits.py::load_benchmark_circuit`: the INDEP level, further decomposed to standard 1- and 2-qubit gates, with `measure_all()` if unmeasured. Don't use the ALG level: its composite gates (`qft`, `Oracle`, `Q`) can't be cut or simulated by Aer, and hide the real depth from duration estimates.
2. **Schedule** (`pipeline/schedule/schedule_phase.py`): `PreSchedulePhase` cuts any circuit larger than the biggest machine, then the algorithm assigns machines and order. No circuits run here.
3. **Execution** (`pipeline/execution/orchestrator.py`): event loop on a virtual clock; dispatches batches, runs them on Aer, reconstructs cut circuits, computes metrics, and draws the Gantt chart.

### `JobInfo` lifecycle & data flow

A submitted circuit (`JobInfo`, wrapped in `SchedulerJobInfo`) can be split by circuit cutting (`parent_job` / `children_jobs`), by shot distribution (`shot_parent` / `shot_shards`), or both (always **cut first, then split shots**), before being merged back into a single `ExecutionResult` under the original job name:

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

### Terminology

- **`job_info` vs `job_information`**: `ExecutionResult.job_info` and `SchedulerJobInfo.job_information` (aliased by `SchedulerJobInfo.job_info`) both reference the underlying `JobInfo`.
- **`workload`**: In `SimulationConfig.workload` and `experiments/`, "workload" means the full set of submitted circuits. Inside `QGroup` and `QuFlex`, it follows Orenstein & Chaudhary's paper notation for a single co-located batch/group of circuits executing together on one QPU.

`SimulationConfig` (`core/simulation_config.py`) is the single source of truth, so new parameters belong there and in `configs/*.yaml` rather than in CLI flags or globals. An algorithm's own constructor arguments go in `scheduling.algorithm_params.<Name>`; `run_pipeline` passes them when the algorithm is given by name. Paper algorithms that need calibration-based estimates share `src/qsched/algorithms/estimators.py` (compiles exactly as the engine does). Schedulers live in `src/qsched/algorithms/{baselines,heuristics,optimizers,learned}/`, while heavy learned components (models, gym environments, checkpoint loading) live in `src/qsched/algorithms/learning/` and are imported lazily so other algorithms don't load torch. FidelityGNN, SCIM_MILQ_RL, DRLQ and QFOR take a `model_path` (default `checkpoints/<Name>/`, trained checkpoints committed there; each directory's `train_config.json` says how it was made); without one the RL algorithms raise `FileNotFoundError`. The configs and `experiments/matrix.yaml` run FidelityGNN with `algorithm_params.FidelityGNN.predictor: gnn`. Training scripts live in `experiments/train/` (`qfor.py`, `drlq.py` with the Rainbow learner in `learning/rainbow.py`, `fidelity_gnn.py`, `scim_milq_rl.py`; `--smoke` checks each pipeline in seconds; see its README). They draw workloads like the matrix's from `learning/workloads.py` with seeds 10000+ (training) and 20000+ (validation); `check_disjoint` refuses a seed any matrix suite evaluates on. Without an explicit config, `configs/default_batch.yaml` is used.

## Execution model

- **Time is virtual.** Batch duration is shots × (transpiled circuit's estimated duration + the machine's `rep_delay`), via `utils/timing.py::shots_duration`, not wall clock. `rep_delay` (the wait between shots) is `MachineCharacteristic.rep_delay`: the backend's `default_rep_delay` (250 µs on the IBM fake backends, which dominates a shot of a small circuit) unless `execution.rep_delay` overrides it; set it to 0 only to reproduce gate-time-only results. A joint cutting batch pays it for every shot of every subexperiment circuit. `estimate_job_duration` in `utils/timing.py` (used by FFD and LPT) is different: it returns depth × shots × `num_circuit_runs` (a cut subcircuit's subexperiment count, 6^k) on the untranspiled circuit, a relative value with no gate times or `rep_delay`. This is a deliberate modeling choice: schedulers see only pre-compilation information, so don't add `rep_delay` or transpiled durations to it.
- **Execution follows the schedule.** The engine adds no scheduling decisions: it keeps each job's machine, dispatch order and dependencies, and only batches jobs the schedule lets run together. Multi-programming comes from the algorithm's constraints, never from the engine overriding them.
- **Batches:** `JobDispatcher` picks jobs that fit the machine's remaining qubits, and they run together as one composite circuit. A batch containing any cut subcircuit takes the joint-execution path in `BatchExecutor`; otherwise it takes the standard multi-programming path. Both paths compile with `circuit_composer.py::build_pass_manager` (optimization level 1, ALAP scheduling so idle time becomes noisy delays) and take `initial_layout` from the `LayoutStrategy`; keep them on that one function.
- **Scheduling latency:** `schedule_latency` is the algorithm's wall time minus subexperiment generation (`SchedulingCutterHelper.cut_job`), with its console output held back during timing. Generation time, PreSchedule's included, goes to `cutting_time` (its own CSV column). An algorithm may define `prepare(machines)`, which `SchedulePhase` calls before the clock starts; the four learned algorithms load their model (and torch/SB3) there, and that time goes to `setup_time` (CSV column), not latency. Keep anything that depends on the jobs inside `execute`.
- **Job states:** `PENDING → RUNNING → SUCCEEDED | FAILED`. Jobs whose dependencies failed become `BLOCKED`.
- **Cut jobs:** when the last subcircuit finishes, `ReconstructionHandler` adds a new result under the parent's name. `MetricsCalculator` counts only jobs with no parent, so a cut circuit counts once. Per-subcircuit fidelity is meaningless, since it compares the same counts against themselves; only the parent's fidelity counts. A cut job with a failed or blocked subcircuit gets a parent result from `finalize_unreconstructed_parents`, so totals always add up to the submitted circuits. A parent's `execution_time` is the merged busy time of its subcircuits.
- **Crosstalk:** `pipeline/execution/crosstalk.py` adds Murali et al.'s conditional crosstalk on top of the backend noise model, on both batch paths: a two-qubit gate whose ALAP time interval overlaps a neighbouring one (disjoint pairs linked by a coupling edge) gets an extra depolarizing channel worth `(k-1) × ε_gate`, as a `Kraus` instruction. `k` is `execution.crosstalk_factor` (default 2.0, 1.0 = off), the one assumed parameter; ε comes from the backend target. Noisy runs must use `crosstalk.py::noisy_simulator` (statevector method): Aer 0.17 rejects `QuantumError` instructions ("Kraus is empty", sometimes a segfault), and with density_matrix its SamplerV2 drops memory of some QPD registers. The joint path uses Aer's `SamplerV2`, since qiskit-ibm-runtime's rejects non-ISA instructions. Exposure (share of 2-qubit gate executions next to a simultaneous neighbour) is recorded per batch and as `crosstalk_exposure`, whatever `k`.
- **Ideal reference:** every fidelity is measured against the exact distribution from `utils/ideal_distribution.py::ideal_counts` (statevector probabilities × shots, as float expected counts), computed from each job's own circuit, never sampled. Only circuits with mid-circuit measurement, reset or classical control fall back to a seeded Aer sample. A cut parent is scored the same way: `CircuitReconstructor` reconstructs over every qubit, then projects onto the parent circuit's own measured clbits (`ideal_distribution.py::measurement_map` + `project_to_clbits`, marginalising unmeasured qubits such as DJ's ancilla) and compares with `ideal_counts(parent.circuit)`; the parent's `distribution_no_noise` is that ideal, `distribution_with_noise` the reconstruction. Count keys follow Qiskit's convention (clbit 0 rightmost) on both batch paths; `BatchExecutor.split_counts` must keep it, or counts of one job run on both paths (batches, shards) mix two bit orders.
- **Seeding:** every simulator run (Aer noisy, `SamplerV2`, the ideal fallback) takes its seed from `utils/seeding.py::derive_seed(execution.seed, <stream>)`: the batch id for batch runs, `("reconstruction", parent_name)` for the baseline. The same config and environment gives identical results, and different batches draw independent samples, which shot shards and multi-batch jobs rely on. Never pass `execution.seed` straight to a simulator; add a new stream for any new simulator call. The transpiler uses `execution.seed` directly, since it does not sample shots.
- **Keys:** the `machines` dict is keyed by the backend's own name (`fake_belem`), not the config's class name (`FakeBelemV2`).
- **Shot shards:** `ShotDistributionHelper` (`pipeline/schedule/shots/`) splits a root job or a cut subcircuit into shard jobs (`JobInfo.shot_parent`), each assignable to its own machine. When the last shard succeeds, `ReconstructionHandler` merges counts and QPD results (`pipeline/execution/shot_merger.py`) into a result under the original name (`assigned_machine="shot_merge"`); a merged subcircuit then feeds cut reconstruction. Shards have no `parent_job`, metrics skip them, and `finalize_unmerged_shards` runs before `finalize_unreconstructed_parents`. Cut first, then split: shards can't be cut or re-split, and the orchestrator rejects a schedule containing a split job together with its shards, or missing a shard.
- **Extension points:** `ExecutionPhase` accepts an injected dispatcher, batch executor, layout strategy, reconstruction handler, and reporter (protocols in `pipeline/execution/interfaces.py`). `SilentTimelineReporter` turns off timeline logging.

## Batch runner and analysis

`qsched-batch` writes `results/<timestamp>.csv` one row per algorithm. If `batch.auto_compare` is on, it then calls `analysis/report_generator.py::run_comparison`, which writes `comparison_report.md` and charts to `analysis_<timestamp>/` next to the CSV.

Each row records `workload_fingerprint` (a hash of the actual jobs and machines), `dependency_versions`, `git_commit`, and `config_json`. `run_comparison` refuses rows from different setups unless called with `allow_incompatible=True` (`--allow-incompatible` in `qsched-compare`). `qsched-batch` exits 1 if any algorithm fails.

To add a CSV column, update both `RESULT_HEADERS` and `build_result_row` in `src/qsched/cli/batch.py`, and make sure `utils/serialization.py::serialize_result` provides the value.

## Experiment matrix

`experiments/` holds the paper's experiments: `matrix.yaml` (32 algorithms in `algorithm_groups` baseline / reference / tier1 / tier2, which must partition `defaults.algorithms`; scenarios S1-S4, machine sets, circuit families, suites `smoke`/`local`/`full`), `run_experiments.py` (one process per run with a hard timeout, parallel `--workers`, resumes from `runs.csv`), `summarize.py` (means, 95% CIs, Friedman tests and average ranks overall and per group: `ranks.csv`, `group_ranks.csv`), `analyze.py` (Nemenyi CD diagrams, Wilcoxon + Holm on `analysis.planned_pairs`, Spearman, Pareto fronts, factor effects, scaling heatmaps, Gantt from `json/`; writes `analysis/`), `run_full.sh` (server run end to end: checks, tests, smoke, suite with retries, summarize, analyze, archive) and `describe_dataset.py` (regenerates `DATASET.md`). Outputs go to `experiments/results/<suite>/` (gitignored by the `results/` rule). `run_one.py` always passes a Gantt path, so experiment runs never touch `results/charts/`. See `experiments/README.md` for running `full` on a server.

## Known gotchas

- **Workload precedence:** explicit `workload.jobs` wins over `workload.generator`; the generator is used only when `jobs` is empty or absent.
- **Batch workers are not per-algorithm.** `qsched-batch` uses one `ProcessPoolExecutor(max_workers=1)` for the whole run, so algorithms share a process, despite the "isolated" wording in the docs. A timeout also doesn't kill the worker: the timed-out job keeps running and later algorithms queue behind it while their own timeout clocks run.
- **`cutting_policy: half` means equal-sized pieces**, not recursive halving: 12 qubits at capacity 5 gives `[4, 4, 4]`. `SchedulingCutterHelper.calculate_cluster_sizes` is the only sizing code.
- **QGroup's callbacks need `bind(jobs, machines)`** before calling `qgroup()` directly (`execute` does it): the runtime and EPST estimates compile circuits for each machine, cached per job and per workload. Machines without a backend (unit tests) fall back to a depth proxy and EPST 1.
- **Dense circuits can't be cut.** QFT and Grover couple every qubit pair, so no assignment avoids many cuts (QFT6 split [5,1] needs 6^5 subexperiments). The matrix uses `qftentangled` (QFT on a GHZ state), not `qft`: plain QFT's output on |0..0> is exactly uniform, so its fidelity is identical for every algorithm. An oversized job over the cut budget is *rejected* by PreSchedule: `SchedulePhase.rejected`, passed to `ExecutionPhase.execute(rejected_jobs=...)`, gets a FAILED result with reason `uncuttable: ...` and counts in `rejected_jobs` (CSV column) as well as `failed_jobs`.
- **Reconstruction is O(4ⁿ)** in the parent's qubit count (a direct inverse Walsh-Hadamard sum, not a fast transform), which limits how large a cut circuit can be.
- **Dependencies:** `requirements.txt` is a verified clean install (Qiskit 2.3.1: `pip check` clean, tests pass). The CSV's `dependency_versions` shows what any given result actually ran on.
