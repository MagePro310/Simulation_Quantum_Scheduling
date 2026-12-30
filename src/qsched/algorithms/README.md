# Algorithm Developer Guide

The [`src/qsched/algorithms/`](.) directory hosts scheduling algorithms for the quantum simulation platform.

---

## 1. Directory Overview

Shared infrastructure:

- [`registry.py`](registry.py): `SchedulingAlgorithm`, the `execute(scheduler_job, machines)` protocol (PEP 544), `@register_algorithm` (one exact, case-sensitive name per algorithm), `get_algorithm(name)`, `list_algorithms()`.
- [`common.py`](common.py): helpers several algorithms share. To write the schedule, use `queue_batches` (jobs of a batch run together, each batch after the previous one) or `queue_one_at_a_time` (one job at a time per machine) rather than setting `assigned_machine` / `dispatch_order` / `depends_on` by hand. Also `arrival_order` (the job order of every FIFO algorithm), `round_robin`, `merge_dependencies`, `estimate_job_duration`.
- [`estimators.py`](estimators.py): calibration-based estimates shared by the paper algorithms (compiles as the engine does): `processing_time`, `estimated_fidelity` (job compiled alone, 1.0 without calibration), `success_probability`, `compile_alone`, `compile_jobs`. Also which machines a job may go to: `fits`, and `fitting_machines`, which raises the "fits no machine" error naming the algorithm.
- [`placement.py`](placement.py): where a job's qubits go on a device, for algorithms whose papers place them: `best_placement` (mapomatic's least noisy layout) and `region_placements` (one per connected region, best first; `region_layout` for a region you choose). Set `job.initial_layout` to the chosen `Placement.layout`; every job of a batch then needs one, on different qubits. Leave it None and Qiskit places the batch.
- [`utils/circuits.py`](../utils/circuits.py): `NON_GATES`, the operations left out of gate counts and depths (shared with the pipeline).
- [`baselines/`](baselines/): this repository's heuristics (group `ours`) and the baseline policies (`FFD`, `FFD_v2`, `Adaptive_FFD`, `LPT`, `Greedy`, `Random`, `RoundRobin`, etc.).
- [`heuristics/`](heuristics/): domain and shot-splitting heuristics (`CutAndShoot`, `FitCut`, `MTMB`, `QCRAFT_Shotwise`, `QOS`, `ResourceAware`).
- [`optimizers/`](optimizers/): MILP/ILP, NSGA-II/III, and scatter-search optimizers (`MILQ`, `NoTaDS`, `QCOEM`, `QGroup`, `Qonductor`, `QuFlex`, `SCIM_MILQ_Meta`).
- [`learned/`](learned/): the schedulers that use trained ML/RL models (`FidelityGNN`, `SCIM_MILQ_RL`).
  - [`learned/ml/`](learned/ml/): their networks, gym environments, datasets and training helpers (imported lazily, so other algorithms never load torch).
- [`__init__.py`](__init__.py): `ALGORITHM_MODULES`, each algorithm name and the module that registers it. `get_algorithm(name)` imports only that module.

One module per algorithm, grouped as in `experiments/analysis.yaml` (`algorithm_groups`):

| Group | Module | Algorithm |
| --- | --- | --- |
| ours | [`baselines/ffd.py`](baselines/ffd.py) | FFD: First Fit Decreasing bin packing |
| ours | [`baselines/ffd_v2.py`](baselines/ffd_v2.py) | FFD_v2: cut every eligible circuit up front, then FFD |
| ours | [`baselines/adaptive_ffd.py`](baselines/adaptive_ffd.py) | Adaptive_FFD: cut only to fill a bin's slack |
| ours | [`baselines/lpt.py`](baselines/lpt.py) | LPT: longest job first, no multi-programming |
| baseline_policies | [`baselines/reference_policies.py`](baselines/reference_policies.py) | Greedy, Random, RoundRobin, ParallelRoundRobin, BestFidelity, SEF, FDF, QuCloudPlus (its qubit mapping: [`baselines/qucloud_mapping.py`](baselines/qucloud_mapping.py)) |
| baseline_policies | [`heuristics/cut_and_shoot.py`](heuristics/cut_and_shoot.py) | Vanilla, CutOnly, ShotwiseOnly (Cut&Shoot's baselines) |
| reimplemented | [`optimizers/qgroup.py`](optimizers/qgroup.py) | QGroup: grouping + MILP (Orenstein & Chaudhary, QCE 2024) |
| reimplemented | [`optimizers/quflex.py`](optimizers/quflex.py) | QuFlex: QGroup + adaptive cutting (Kulkarni et al., SCI 2025) |
| reimplemented | [`optimizers/milq.py`](optimizers/milq.py) | MILQ: time-indexed MILP for makespan (Seitz et al., arXiv:2311.17490) |
| reimplemented | [`optimizers/scim_milq_meta.py`](optimizers/scim_milq_meta.py) | SCIM_MILQ_Meta: scatter search (Seitz et al., QCE 2024) |
| reimplemented | [`learned/scim_milq_rl.py`](learned/scim_milq_rl.py) | SCIM_MILQ_RL: PPO agent of SCIM MILQ (needs a checkpoint) |
| reimplemented | [`optimizers/qcoem.py`](optimizers/qcoem.py) | QCOEM: NSGA-II/III + AASF selection (Pham et al., arXiv:2607.25358) |
| reimplemented | [`heuristics/resource_aware.py`](heuristics/resource_aware.py) | ResourceAware: intact / cut-on-one / cut-across plans (Howe et al., arXiv:2610.30482) |
| reimplemented | [`learned/fidelity_gnn.py`](learned/fidelity_gnn.py) | FidelityGNN: predicted fidelity vs load share (Fulginiti et al., arXiv:2609.09980) |
| not in the experiments | [`heuristics/cut_and_shoot.py`](heuristics/cut_and_shoot.py) | CutAndShoot: cutting + shot distribution (Bisicchia et al., IEEE TQE 2026) |
| reimplemented | [`optimizers/notads.py`](optimizers/notads.py) | NoTaDS: cut + ILP placement (Bhoumik et al., arXiv:2309.06005) |
| not in the experiments | [`heuristics/fitcut.py`](heuristics/fitcut.py) | FitCut: community-based wire cutting (Kan et al., QCE 2024) |
| reimplemented | [`optimizers/qonductor.py`](optimizers/qonductor.py) | Qonductor: NSGA-II fidelity vs JCT (Giortamis et al., SC 2025) |
| reimplemented | [`heuristics/qos.py`](heuristics/qos.py) | QOS: estimator, multi-programmer, scheduler (Giortamis et al., OSDI 2025) |
| reimplemented (added later) | [`heuristics/mtmb.py`](heuristics/mtmb.py) | MTMB: the oldest job plus up to K similar ones (Zheng et al., CMC 2024) |
| reimplemented (added later) | [`heuristics/qcraft_shotwise.py`](heuristics/qcraft_shotwise.py) | QCRAFT_Shotwise: shots split over the QPUs, AL-FIFO batches on each (Bisicchia et al., IST 2026) |

Trained checkpoints live in [`checkpoints/`](../../../checkpoints/) at the repository root; see
[`docs/algorithms.md`](../../../docs/algorithms.md) for each algorithm's modelling choices.

---

## 2. Adding a New Algorithm in 3 Steps

### Step 1: Implement the Class with `@register_algorithm`

Create a module in the matching subpackage, e.g. `src/qsched/algorithms/heuristics/my_algo.py`:

```python
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic

@register_algorithm("MyAlgo")
class MyAlgo:
    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        machine_names = list(machines.keys())
        for idx, job in enumerate(scheduler_job.values()):
            job.assigned_machine = machine_names[idx % len(machine_names)]
            job.dispatch_order = idx
        return scheduler_job
```

An algorithm that loads something heavy and job-independent (a trained model, its
library) can do it in an optional `prepare(self, machines)`. The schedule phase calls it
before timing `execute` and reports its time as `setup_time`, not `schedule_latency`.
`execute` should still work without it, so call `self.prepare(machines)` there if it has not
run yet (see `learned/scim_milq_rl.py`).

### Step 2: Add it to `ALGORITHM_MODULES` in `src/qsched/algorithms/__init__.py`

```python
ALGORITHM_MODULES: dict[str, str] = {
    ...
    "MyAlgo": f"{_HEURISTICS}.my_algo",
}
```

`get_algorithm("MyAlgo")` imports this module (which registers the class) only when MyAlgo is run.

### Step 3: Run Immediately

- **Single CLI Run**:
  ```bash
  qsched-run -a MyAlgo
  ```
- **Batch Benchmark**:
  Add `"MyAlgo"` to `batch.algorithms` in your YAML config (for example [`configs/default_batch.yaml`](../../../configs/default_batch.yaml)).

---

## 3. Circuit Cutting Helper

Use [`SchedulingCutterHelper`](../pipeline/schedule/cutting/schedule_cutter_helper.py) within your algorithm for on-demand circuit partitioning:

```python
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

# Batch cut oversized jobs
cut_jobs = SchedulingCutterHelper.cut_jobs(scheduler_job, target_qubits=max_capacity)

# Cut single job to fit bin slack
if SchedulingCutterHelper.can_cut(job):
    sub_jobs = SchedulingCutterHelper.cut_job(job, cluster_sizes=[slack, remainder])
```

`cut_job` and `estimate_cut` always cut two-qubit gates into exactly the sizes given.
`cut_to_fit(job, max_width)` (and `cut_jobs`) only promise pieces of at most `max_width`
qubits, and follow `scheduling.cut_type`: `gate`, `wire` (LO wire cuts, qiskit-addon-cutting's
`find_cuts` + `cut_wires`) or `auto` (the cheaper of both). A wire cut adds a qubit, so use
these only where any number and size of pieces up to `max_width` is fine; `estimate_fit`
costs such a cut without generating it.

---

## 4. Shot Distribution Helper

Use [`ShotDistributionHelper`](../pipeline/schedule/shots/shot_split_helper.py) to run one job's shots on several machines. The job is replaced by shard jobs; give each shard its own `assigned_machine` and `dispatch_order`. When every shard succeeds, the engine merges their counts (and, for a cut subcircuit, their QPD results) back under the original job's name, then reconstructs the cut parent as usual.

```python
from qsched.pipeline.schedule.shots import ShotDistributionHelper

# Cut first, then distribute shots: shards cannot be cut or split again
if ShotDistributionHelper.can_split(job):
    shards = ShotDistributionHelper.split_shots(job, [700, 324])  # or an int for equal shards
    for (name, shard), machine in zip(shards.items(), ["fake_belem", "fake_bogota"]):
        shard.assigned_machine = machine
        shard.dispatch_order = next_order[machine]
    # Return the shards in place of `job`; returning both is rejected at execution
```

A dependency on the original job waits for all of its shards.
