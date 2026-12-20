# qsched: Quantum Circuit Scheduling Simulator

A discrete-event simulator for scheduling quantum circuits on clusters of IBM fake backends, with
**multi-programming** (several circuits sharing one QPU) and **circuit cutting** (QPD via
`qiskit-addon-cutting`). It is a research benchmark: 32 scheduling algorithms, from bin packing to
MILP, evolutionary search and reinforcement learning, run on identical workloads and are compared
on makespan, waiting time, fidelity and utilisation.

New to quantum scheduling? [docs/concepts.md](docs/concepts.md) explains the terms (QPD,
subexperiments, multi-programming, makespan, EPST, ...) in a few pages.

## Features

- **Discrete-event engine** on a virtual clock: arrivals, dependencies, batches and shot timing
  from transpiled circuit durations plus each backend's `rep_delay`.
- **Multi-programming**: jobs that fit a QPU's free qubits run together as one composite circuit.
- **Circuit cutting**: gate, wire or automatic LO cuts, joint execution of subexperiments and
  exact reconstruction of the parent distribution.
- **Noise**: IBM fake backend noise models on Qiskit Aer, plus conditional crosstalk between
  simultaneous neighbouring two-qubit gates.
- **Reproducible**: every simulator run is seeded; each result row records a workload fingerprint,
  dependency versions, the git commit and the full config.
- **Pluggable algorithms**: `@register_algorithm("Name")` adds a scheduler without touching the engine.

## Installation

Requires Python 3.12.

```bash
conda create -n scquan python=3.12 -y
conda activate scquan
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Usage

```bash
qsched-run --list                                   # registered algorithms
qsched-run -a FFD                                   # one algorithm, default config
qsched-run -a QGroup -c configs/qft_experiment.yaml \
    --json-output out.json --gantt-output out.png

qsched-batch --config configs/large_workload.yaml   # every algorithm in batch.algorithms
qsched-compare results/<timestamp>.csv              # rebuild report and charts from a CSV
```

`qsched-run -a FFD` on the default config (4 GHZ circuits of 2-7 qubits, two 5-qubit
devices) prints the input, the mandatory cut of the 7-qubit circuit, a timeline of
batches, and a summary:

```text
Created circuit jobs: [job1: 2 qubits] [job2: 2 qubits] [job3: 3 qubits] [job4: 7 qubits]
Created quantum machines: [fake_belem: 5 qubits] [fake_bogota: 5 qubits]
[Circuit Cutting Tool] Cutting job4 (7 qubits) into clusters [5, 2]...
  -> Generated 2 subcircuits: [5, 2] qubits (overhead: 9)
Executing scheduling algorithm: FFD
...
│ Dispatch : fake_belem      → job4_sub_A (1024 shots (cut subcircuits))
│ Dispatch : fake_bogota     → job3, job1 (1024 shots)
...
  • Virtual Makespan        : 3.190766 s
  • Completed Jobs          : 4 succeeded, 0 failed, 0 blocked
  • Avg Fidelity (Qubit-wt) : 0.7872
  • Cluster Qubit Util      : 40.86%
```

The Gantt chart goes to `results/charts/FFD_gantt.png`. Runs are seeded, so the same
config gives the same numbers (only the wall-clock latencies change).

All parameters (workload, machines, scheduling, execution, batch) come from one
`SimulationConfig`, loaded from YAML; without `-c`/`--config`, `configs/default_batch.yaml` is
used. Outputs go to `results/` (CSV, comparison report, Gantt charts), which is not tracked by git.

### Paper experiments

The experiments live in [`experiments/`](experiments/README.md): each tests a hypothesis on how the
system works, with its prediction written down before the runs. `smoke` checks the pipeline on a
laptop; `check` (2 304 runs) and `full` (45 440) are for a compute server. Runs are computed once into
a shared store; the analysis then reads them from there.

```bash
python experiments/run/run_experiments.py --suite smoke --workers 4   # compute
python experiments/run/collect.py --suite smoke                       # pick the suite's runs, then analyse
python experiments/analysis/summarize.py experiments/results/smoke/runs.csv
python experiments/analysis/analyze.py experiments/results/smoke/runs.csv
```

The four learned algorithms (FidelityGNN, SCIM_MILQ_RL, DRLQ, QFOR) load trained checkpoints from
[`checkpoints/`](checkpoints/); [`experiments/train/`](experiments/train/README.md) retrains them.

## Project structure

```text
.
├── src/qsched/
│   ├── cli/                 # qsched-run, qsched-batch, qsched-compare
│   ├── core/                # dataclasses: JobInfo, MachineCharacteristic, SimulationConfig, results
│   ├── pipeline/            # the three phases, called by pipeline/runner.py::run_pipeline
│   │   ├── input/           #   1. benchmark circuits and backends
│   │   ├── schedule/        #   2. mandatory cutting, then the algorithm (cutting/, shots/ helpers)
│   │   └── execution/       #   3. event loop, batches on Aer, reconstruction, metrics
│   ├── algorithms/          # registry, shared estimators, categorized schedulers
│   │   ├── baselines/       #   FFD variants, LPT (ours), and baseline policies
│   │   ├── heuristics/      #   domain heuristics and utility/shot-splitting schedulers
│   │   ├── optimizers/      #   MILP/ILP, NSGA-II/III, and scatter-search optimizers
│   │   └── learned/         #   schedulers that use trained ML/RL models
│   │       └── ml/          #     their networks, gym environments and training helpers
│   ├── analysis/            # comparison report, charts, Gantt chart
│   ├── utils/               # circuits, timing, fidelity, ideal distributions, seeding, provenance
│   ├── backends.py          # IBM fake backend loader
│   ├── log.py               # progress messages (logging; --quiet hides them)
│   ├── matrix.py            # experiment matrix (generate.yaml): loading it, one workload's config
│   └── paths.py             # default locations (configs, checkpoints, results)
├── configs/                 # simulation configs (YAML)
├── checkpoints/             # trained models of the learned algorithms
├── experiments/             # generate.yaml (what to simulate), analysis.yaml (what to read), and:
│   ├── run/                 #   compute runs into the shared store, collect a suite's runs
│   ├── analysis/            #   summary tables, statistical tests, figures
│   ├── dataset/             #   description of the dataset
│   ├── train/               #   training scripts of the learned algorithms
│   └── tools/               #   compare results before and after a refactor
├── tests/                   # unit/, algorithms/, training/
├── docs/                    # architecture and algorithm reference
└── paper/                   # LaTeX source of the paper
```

## Where to start reading

One simulation is one call of `run_pipeline`. Reading these files in order follows it end
to end (paths under `src/qsched/`):

1. [`pipeline/runner.py`](src/qsched/pipeline/runner.py): the whole run in one short function.
2. [`core/job.py`](src/qsched/core/job.py): `JobInfo`, `SchedulerJobInfo`, `ExecutionResult`,
   the three objects every phase passes along.
3. [`pipeline/input/input_phase.py`](src/qsched/pipeline/input/input_phase.py): config to
   circuits and machines.
4. [`pipeline/schedule/schedule_phase.py`](src/qsched/pipeline/schedule/schedule_phase.py) and
   [`pre_schedule.py`](src/qsched/pipeline/schedule/pre_schedule.py): mandatory cuts, then the
   algorithm, timed.
5. [`algorithms/baselines/ffd.py`](src/qsched/algorithms/baselines/ffd.py): the simplest
   complete algorithm; read `execute`, then `pack`.
6. [`pipeline/execution/orchestrator.py`](src/qsched/pipeline/execution/orchestrator.py): the
   event loop that runs the schedule; its module docstring lists the four steps of each
   iteration.

After that, [docs/architecture.md](docs/architecture.md) covers what the engine models and
[docs/algorithms.md](docs/algorithms.md) what each algorithm does.

## Documentation

- [docs/concepts.md](docs/concepts.md): the terms of quantum scheduling and circuit cutting.
- [CONTRIBUTING.md](CONTRIBUTING.md): where each kind of change belongs, the shared helpers to use,
  and how to check that a change left results unchanged.
- [docs/architecture.md](docs/architecture.md): the pipeline, the execution model, batch results
  and known pitfalls.
- [docs/algorithms.md](docs/algorithms.md): the algorithm contract and what each of the 32
  algorithms implements.
- [src/qsched/algorithms/README.md](src/qsched/algorithms/README.md): adding a new algorithm.
- [experiments/README.md](experiments/README.md): running the experiment matrix.

## Adding an algorithm

Create a module in the appropriate subpackage (for example `src/qsched/algorithms/heuristics/my_algorithm.py`):

```python
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic


@register_algorithm("MyAlgorithm")
class MyAlgorithm:
    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        machine_names = list(machines)
        for idx, job in enumerate(scheduler_job.values()):
            job.assigned_machine = machine_names[idx % len(machine_names)]
            job.dispatch_order = idx
        return scheduler_job
```

Add its name and module to `ALGORITHM_MODULES` in `src/qsched/algorithms/__init__.py` (the registry
imports only the module of the algorithm it runs), then run `qsched-run -a MyAlgorithm`. Every returned job needs an `assigned_machine`; see
[docs/algorithms.md](docs/algorithms.md#algorithm-contract) for the other rules.

## Development

```bash
pytest tests                  # full suite (about 2 minutes); see tests/README.md
pytest tests/unit             # engine, cutting and utilities only
pytest tests --cov            # with coverage
ruff check src tests experiments   # lint (rules in pyproject.toml)
mypy                          # type check (the whole src/qsched package)
```

Commit messages use an `[add]` / `[update]` / `[refactor]` prefix.

## License

[MIT](LICENSE)
