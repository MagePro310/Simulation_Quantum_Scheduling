# Tests

```bash
pytest tests                       # everything (about 2 minutes)
pytest tests/unit                  # the engine, cutting, metrics, CLIs (under 1 minute)
pytest tests/algorithms            # one file per scheduling algorithm
pytest tests/training              # the training scripts in --smoke mode (subprocesses)
pytest tests --cov                 # with line and branch coverage of src/qsched
```

## Layout

| Directory | What it checks |
| --- | --- |
| `unit/` | One part of the engine at a time: input, cutting and cut placement, shot distribution, compilation, crosstalk, the ideal reference and fidelity, metrics, seeding, provenance, the config, the CLIs, `qsched.matrix` and `qsched.log`; also the experiment matrices, the run store and the analysis scripts of `experiments/` |
| `algorithms/` | Each algorithm against its paper (`test_<name>_paper.py`), the registry, and properties every schedule must have (`test_schedule_validity.py`) |
| `training/` | Each `experiments/train/*.py` script runs end to end in `--smoke` mode and never touches an evaluation seed |

## Writing a test

- **Build inputs with `helpers.py`** (importable as `helpers`; `pyproject.toml` puts `tests/`
  on the path): `scheduler_job("j1", 3)`, `benchmark_job(...)`, `circuit_job(...)`,
  `belem_jakarta()`, `belem_bogota()`, `cluster(name=FakeBackend)`, `abstract_machines(5, 7)`.
  Check a schedule with `machine_queue(result, machine)` and `assert_one_at_a_time(result)`.
- **Use real fake backends** when the test is about noise, compilation or estimates;
  `abstract_machines` (no backend) when it is only about capacities and ordering, which is
  faster.
- **Charts:** `conftest.py` sends default Gantt charts to a temporary directory, so a test
  that runs the engine never rewrites `results/`.
- **No process forking** in a test that may run after torch is loaded (the learned
  algorithms): run the work in-process or in a thread (see `unit/test_cli.py`, which
  swaps qsched-batch's process pool for a thread pool).
- One property per test, named after it (`test_jobs_on_one_device_run_one_at_a_time`); an
  algorithm test cites the equation or section of the paper it checks.
