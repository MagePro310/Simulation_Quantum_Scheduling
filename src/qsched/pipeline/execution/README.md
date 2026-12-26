# Execution Engine Guide

The [`src/qsched/pipeline/execution/`](.) module manages the discrete-event execution engine, multi-programming co-location, and circuit cutting reconstruction.

---

## 1. Module Overview

| File | Primary Responsibility |
| :--- | :--- |
| [`orchestrator.py`](orchestrator.py) | **ExecutionPhase**: Core engine managing virtual timeline (`now`), min-heap event queue, and machine state transitions. |
| [`interfaces.py`](interfaces.py) | **Layout strategy**: `LayoutStrategy`, the physical layout of each batch whose qubits the scheduling algorithm did not place (`SchedulerJobInfo.initial_layout`); the base class leaves it to Qiskit, subclass it to place batches yourself. |
| [`job_dispatcher.py`](job_dispatcher.py) | **Dispatcher**: Evaluates arrival times, DAG dependencies, strict/backfill policies, and cascade error handling. |
| [`batch_executor.py`](batch_executor.py) | **Batch Executor**: Coordinates multi-programming batch preparation and execution against Qiskit Aer. |
| [`circuit_composer.py`](circuit_composer.py) | **Composer**: Packs independent circuits or QPD subexperiments onto a shared QPU register. |
| [`crosstalk.py`](crosstalk.py) | **Crosstalk**: Raises the error of neighbouring two-qubit gates that run at the same time (`execution.crosstalk_factor`). |
| [`quantum_simulator.py`](quantum_simulator.py) | **Simulator**: Executes noisy or ideal simulations on IBM fake backends via Qiskit Aer. |
| [`reconstruction_handler.py`](reconstruction_handler.py) | **Reconstruction Handler**: Accumulates subcircuit shot outcomes and triggers parent reconstruction. |
| [`circuit_reconstructor.py`](circuit_reconstructor.py) | **Reconstructor**: Reconstructs output bitstring distributions from Z-basis expectation values with a fast inverse Walsh-Hadamard transform over the 2ⁿ Pauli-Z strings of the n-qubit parent. |
| [`shot_merger.py`](shot_merger.py) | **Shot Merger**: Merges the results of a job whose shots ran over several batches or in shards on several machines. |
| [`timeline_reporter.py`](timeline_reporter.py) | **Reporter**: Timeline output: `ConsoleTimelineReporter` (the default) prints it, the base class `TimelineReporter` prints nothing. |
| [`metrics_calculator.py`](metrics_calculator.py) | **Metrics**: Computes makespan, turnaround/waiting times, qubit-time utilization, and fidelity. |

---

## 2. Dependency Injection & Extensibility

`ExecutionPhase` accepts its own `dispatcher`, `batch_executor`, `layout_strategy`, `reconstruction_handler` and `reporter`; each one left out gets the default:

```python
from qsched.pipeline.execution.orchestrator import ExecutionPhase
from qsched.pipeline.execution.timeline_reporter import TimelineReporter

# Run without printing the timeline
silent_phase = ExecutionPhase(reporter=TimelineReporter())
results = silent_phase.execute(machines, scheduled_jobs)
```
