# qsched: Quantum Circuit Scheduling Simulator

A discrete-event simulator for scheduling quantum circuits on clusters of IBM fake backends, with
**multi-programming** (several circuits sharing one QPU) and **circuit cutting** (QPD via
`qiskit-addon-cutting`). It is a research benchmark: 32 scheduling algorithms, from bin packing to
MILP, evolutionary search and reinforcement learning, run on identical workloads and are compared
on makespan, waiting time, fidelity and utilisation.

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

All parameters (workload, machines, scheduling, execution, batch) come from one
`SimulationConfig`, loaded from YAML; without `-c`/`--config`, `configs/default_batch.yaml` is
used. Outputs go to `results/` (CSV, comparison report, Gantt charts), which is not tracked by git.

### Paper experiments

The full experiment matrix (scenarios S1-S4, circuit families, seeds, factor sweeps) lives in
[`experiments/`](experiments/README.md): `smoke` and `local` suites for a laptop, and a `full`
suite of about 22 000 runs for a compute server.

```bash
python experiments/run_experiments.py --suite smoke --workers 4
python experiments/summarize.py experiments/results/smoke/runs.csv
python experiments/analyze.py experiments/results/smoke/runs.csv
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
│   │   ├── baselines/       #   FFD variants, LPT, and reference policies
│   │   ├── heuristics/      #   domain heuristics and utility/shot-splitting schedulers
│   │   ├── optimizers/      #   MILP/ILP, NSGA-II/III, and scatter-search optimizers
│   │   ├── learned/         #   scheduler wrappers for ML/RL models
│   │   └── learning/        #   models and environments of the learned algorithms
│   ├── analysis/            # comparison report, charts, Gantt chart
│   ├── utils/               # timing, fidelity, ideal distributions, seeding, provenance
│   ├── backends.py          # IBM fake backend loader
│   └── paths.py             # default locations (configs, checkpoints, results)
├── configs/                 # simulation configs (YAML)
├── checkpoints/             # trained models of the learned algorithms
├── experiments/             # experiment matrix, runners, statistics, training scripts
├── tests/                   # unit/, algorithms/, training/
├── docs/                    # architecture and algorithm reference
└── paper/                   # LaTeX source of the paper
```

## Documentation

- [docs/architecture.md](docs/architecture.md): the pipeline, the execution model, batch results
  and known pitfalls.
- [docs/algorithms.md](docs/algorithms.md): the algorithm contract and what each of the 32
  algorithms implements.
- [src/qsched/algorithms/README.md](src/qsched/algorithms/README.md): adding a new algorithm.
- [experiments/README.md](experiments/README.md): running the experiment matrix.
- [CLAUDE.md](CLAUDE.md): concise project cheat-sheet (commands, layout, and invariants).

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

Import it in `src/qsched/algorithms/__init__.py` (registration happens at import time), then run
`qsched-run -a MyAlgorithm`. Every returned job needs an `assigned_machine`; see
[docs/algorithms.md](docs/algorithms.md#algorithm-contract) for the other rules.

## Development

```bash
pytest tests                  # full suite (a few minutes)
pytest tests/unit             # engine, cutting and utilities only
ruff check src tests          # lint
```

Commit messages use an `[add]` / `[update]` / `[refactor]` prefix.

## License

[MIT](LICENSE)
