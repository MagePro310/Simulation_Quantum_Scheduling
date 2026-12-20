# Contributing

How to change this repository without breaking what it measures. It is a research
benchmark: a change that shifts results silently is worse than one that fails loudly, so
most of this guide is about knowing where a change belongs and checking its effect.

## Before you start

1. Set up the environment (Python 3.12, conda env `scquan`):

   ```bash
   conda create -n scquan python=3.12 -y && conda activate scquan
   pip install -r requirements.txt && pip install -e ".[dev]"
   ```

2. Read, in this order: [docs/concepts.md](docs/concepts.md) (the terms),
   "Where to start reading" in the [README](README.md) (one run, end to end),
   [docs/architecture.md](docs/architecture.md) before touching the engine and
   [docs/algorithms.md](docs/algorithms.md) before touching an algorithm.
3. Check that everything passes before you change anything:

   ```bash
   ruff check src tests experiments
   mypy                    # type-checks the whole src/qsched package
   pytest tests            # about 2 minutes; pytest tests/unit for the engine only
   ```

## Where to change what

Paths are under `src/qsched/` unless they start with a top-level directory.

| You want to... | Change | Also update |
| --- | --- | --- |
| Add a configuration parameter | the matching dataclass in `core/simulation_config.py` (`WorkloadConfig`, `SchedulingConfig`, `ExecutionConfig`, `BatchConfig`) and its `from_dict` | `configs/default_batch.yaml` (documents every parameter), `experiments/generate.yaml` if experiments vary it, docs. Never a CLI flag or a global |
| Give an algorithm a parameter | its `__init__`; users set it in `scheduling.algorithm_params.<Name>` | the algorithm's entry in `docs/algorithms.md` |
| Add an algorithm | a module in `algorithms/{baselines,heuristics,optimizers,learned}/` (template in `algorithms/README.md`), its name and module added to `ALGORITHM_MODULES` in `algorithms/__init__.py` | `docs/algorithms.md`; `experiments/generate.yaml` (`algorithms`) and `experiments/analysis.yaml` (exactly one of `algorithm_groups` and one of `decisions`); a test in `tests/algorithms/` |
| Change how circuits are cut | `pipeline/schedule/cutting/`: `schedule_cutter_helper.py` (the API algorithms call), `cut_placement.py` (which qubits go where), `cutter_pipeline.py` (subexperiment generation, wire cuts) | the cutting section of `docs/algorithms.md`; `tests/unit/test_circuit_cutting.py`, `test_cut_placement.py`, `test_wire_cutting.py` |
| Change mandatory-cut sizes (`greedy` / `half`) | `SchedulingCutterHelper.calculate_cluster_sizes` (the only sizing code) | `pipeline/schedule/pre_schedule.py` docstring |
| Change shot distribution | `pipeline/schedule/shots/` (splitting) and `pipeline/execution/shot_merger.py` (merging) | `tests/unit/test_shot_distribution.py` |
| Change compilation (layout, optimization level) | `pipeline/execution/circuit_composer.py::build_pass_manager`, the one function both batch paths and the estimators use | expect every result to change: rerun the experiments |
| Change the noise or crosstalk model | `pipeline/execution/crosstalk.py` (`apply_crosstalk`, `noisy_simulator`) | `docs/architecture.md` ("Noise and crosstalk") |
| Change how long a batch takes | `utils/timing.py::shots_duration` (the engine's virtual time) | not `estimate_job_duration`: that is the schedulers' pre-compilation proxy, kept apart on purpose |
| Change the queue policy (`strict` / `backfill`) | `pipeline/execution/job_dispatcher.py::JobDispatcher._select` | `tests/unit/test_pure_core_metrics.py` |
| Change the fidelity measure or ideal reference | `utils/fidelity.py`, `utils/ideal_distribution.py` | `tests/unit/test_fidelity.py`, `test_ideal_distribution.py` |
| Add a metric to the results | `pipeline/execution/metrics_calculator.py` and `core/schedule_result.py::ExecutionSummary` | `utils/serialization.py::serialize_result`, `cli/batch.py` (`RESULT_HEADERS` and `build_result_row`), `analysis/metrics.py::COMPARISON_METRICS` to show it in reports |
| Add a circuit family | `pipeline/input/benchmark_circuits.py::load_benchmark_circuit` (MQT Bench INDEP level) | `experiments/generate.yaml` (`benchmarks`) |
| Add a backend (QPU model) | `backends.py::get_fake_backend` | `configs/*.yaml`, `experiments/generate.yaml` (`machine_sets`), then retrain FidelityGNN, which must know every machine |
| Add a simulator call | use a seed from `utils/seeding.py::derive_seed(execution.seed, <new stream>)` | never pass `execution.seed` straight to a simulator |
| Retrain a learned algorithm | `experiments/train/` (`--smoke` first; see its README) | the checkpoint in `checkpoints/<Name>/` and its `train_config.json` |
| Change an experiment | `experiments/generate.yaml` for what is simulated, `experiments/analysis.yaml` for what is read, predicted and compared | `experiments/README.md` |
| Change how runs are stored or selected | `experiments/run/run_store.py` (what makes two runs the same), `run_experiments.py`, `collect.py` | `experiments/README.md`; `tests/unit/test_run_store.py` |

## Use the shared helpers

These exist so the same rule is written once. Writing it again by hand is how two
algorithms end up disagreeing on what "a batch" means.

| Need | Use |
| --- | --- |
| Write a schedule where a group of jobs runs together, then the next group | `algorithms/common.py::queue_batches` |
| Write a schedule of one job at a time per machine | `algorithms/common.py::queue_one_at_a_time` |
| Jobs in arrival, then input order | `algorithms/common.py::arrival_order` |
| A job's width | `JobInfo.width` |
| Predicted fidelity of a job alone on a machine | `algorithms/estimators.py::estimated_fidelity` |
| Run time of a job on a machine, as the engine will count it | `algorithms/estimators.py::processing_time` |
| Compile exactly as the engine does | `estimators.compile_alone`, `estimators.compile_jobs` |
| Cut a circuit, or cost a cut | `SchedulingCutterHelper` (`cut_job`, `cut_jobs`, `cut_to_fit`, `estimate_cut`, `estimate_fit`) |
| Status of a job or batch | `core/job.py::JobStatus` (never the bare strings) |
| Shots of a job that sets none | `core/job.py::DEFAULT_SHOTS` |
| Default file locations | `paths.py` (never `Path(__file__).parents[N]`) |
| Progress messages | `log.py::get_logger(__name__)`, then `logger.info(...)` |
| The experiment matrix, one workload's config | `matrix.py` (`load_matrix`, `workload_config`, `parse_seeds`) |

Settings that must apply to one run only (cut budget, cut type) go through
`SchedulingCutterHelper.session(...)`, not by assigning class attributes.

## Check that your change did what you meant

**Tests, lint and types** must pass: `ruff check src tests experiments`, `mypy` and `pytest tests`.
A new behaviour needs a test (see [tests/README.md](tests/README.md) for the layout and the shared
builders); `pytest tests --cov` shows which lines and branches no test reaches.

**A refactor must not change results.** Run the algorithms you touched before and after
the change, on the configs in `configs/`, and compare:

```bash
# before the change (e.g. on a clean checkout of main)
for a in FFD LPT QGroup; do qsched-run -a $a -c configs/large_workload.yaml \
    --json-output /tmp/before/$a.json --gantt-output /tmp/before/$a.png; done
# after the change: the same into /tmp/after, then
python experiments/tools/compare_runs.py /tmp/before /tmp/after
```

Runs are seeded, so only wall-clock timings may differ, and the script ignores those.
A few cases vary between processes even without any change (`FFD_v2`, `QGroup` and
`QuFlex` on `configs/qft_experiment.yaml`; see "Known gotchas" in
[docs/architecture.md](docs/architecture.md)). Run those several times and compare the
set of outcomes.

**A change that is meant to change results** (a new noise model, a different compiler
setting) needs the affected experiments rerun; results from before and after must not be
mixed. `qsched-compare` refuses CSV rows whose setup differs.

## Code conventions

- **Docstrings** in Google style. Every module starts with a docstring saying what it is
  for; every public function says what it returns and any rule that isn't obvious.
- **Algorithm modules** reimplementing a paper open with:
  1. the paper (authors, venue, arXiv or DOI, reference code if any);
  2. the idea in a few lines;
  3. the paper's notation mapped to the names in the code (QGroup's `X[i, b]`: job `i`
     runs in bin `b`; MILQ's `p_jm`: processing time of job `j` on machine `m`; ...). Paper
     symbols are fine as variable names when this table explains them;
  4. every place the implementation departs from the paper, and why.
- **One source of truth:** parameters live in `SimulationConfig`; documentation of the
  engine in `docs/architecture.md`, of the algorithms in `docs/algorithms.md`. Update
  them in the same change as the behaviour they describe.
- **Fail loudly:** an unknown parameter, an unassigned job or an impossible cut should
  raise, not be skipped. Constructors accept only the parameters they use.
- **Logging, not print:** library code reports progress with `logger = qsched.log.get_logger(__name__)`
  (`logger.info`, `logger.warning`), so `--quiet` can hide it. `print` belongs to the CLIs, the
  result report and the execution timeline only.
- **Lint:** `ruff check src tests experiments` enforces the rules in `pyproject.toml`: sorted
  imports, Python 3.12 syntax, likely bugs (`zip` needs `strict=`), cyclomatic complexity
  <= 10, no `print` in library code, a docstring on every public class, method and function.
  Line length 120.
- **Types:** the whole `src/qsched` package is fully annotated and checked by `mypy`
  (configuration in `pyproject.toml`); an unannotated function there is an error.

## Commits

One logical change per commit, with a prefix: `[add]` (new feature, algorithm, test),
`[update]` (behaviour change or fix) or `[refactor]` (no change in results). Say in the
message how you checked a `[refactor]` left results unchanged.
