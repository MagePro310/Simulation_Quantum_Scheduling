# Algorithm Developer Guide

The [`source/algorithm/`](.) directory hosts scheduling algorithms for the quantum simulation platform.

---

## 1. Directory Overview

- [`interfaces.py`](interfaces.py): `ScheduleAlgorithmProtocol` defining the `execute(scheduler_job, machines)` interface (PEP 544).
- [`registry.py`](registry.py): Central registry with `@register_algorithm` (one exact, case-sensitive name per algorithm), `get_algorithm(name)`, and `list_algorithms()`.
- [`common.py`](common.py): Helper functions for sorting and cluster capacity analysis.
- `heuristic/`: Built-in implementations:
  - [`ffd.py`](heuristic/ffd.py): First Fit Decreasing.
  - [`ffd_v2.py`](heuristic/ffd_v2.py): FFD with pre-sort circuit cutting.
  - [`adaptive_ffd.py`](heuristic/adaptive_ffd.py): Adaptive FFD (on-the-fly slack cutting).
  - [`cut_and_shoot.py`](heuristic/cut_and_shoot.py): Cut&Shoot (cut every circuit, then split each fragment's shots across machines).
  - [`lpt.py`](heuristic/lpt.py): Longest Processing Time first.
  - [`qgroup.py`](heuristic/qgroup.py): QGroup (Clustering + MILP, IEEE QCE 2024).
  - [`quflex.py`](heuristic/quflex.py): QuFlex (Kulkarni et al., SCI 2025): QGroup grouping with the Eq. 6 capacity cost, plus Algorithm 1's adaptive cutting of a job whose subcircuits fit the idle qubit slots (Eqs. 7-8); subclass of QGroup.
  - [`milq.py`](heuristic/milq.py): MILQ (time-indexed MILP for makespan, Seitz et al., arXiv:2311.17490).
  - [`scim_milq_meta.py`](heuristic/scim_milq_meta.py): SCIM_MILQ_Meta, the scatter search of SCIM MILQ (Seitz et al., QCE 2024, arXiv:2404.03512): cut-choice-seeded FFD population, swap/move and worst-to-best-machine moves, elite plus most-diverse selection.
  - [`resource_aware.py`](heuristic/resource_aware.py): ResourceAware (per-job intact / cut-on-one-QPU / cut-across-QPUs plan choice, Howe et al., arXiv:2610.30482).
  - [`qonductor.py`](heuristic/qonductor.py): Qonductor quantum scheduler (NSGA-II fidelity vs JCT, pseudo-weight selection, Giortamis et al., SC 2025).
  - [`qos.py`](heuristic/qos.py): QOS estimator + compatibility multi-programmer + balanced scheduler (Giortamis et al., OSDI 2025), error mitigator left out.
  - [`ravi.py`](heuristic/ravi.py): Ravi et al., QCE 2021 (utility = fidelity − normalised queue time; Only-Fid / Only-WT baselines as `policy`).
  - [`appel.py`](heuristic/appel.py): Appel, arXiv:2611.27927 (training-free predicted post-transpilation ESP, tau filter, earliest completion, compile-and-recheck with rollback).
  - [`fidelity_gnn.py`](heuristic/fidelity_gnn.py): FidelityGNN, Fulginiti et al., arXiv:2609.09980 (GNN-predicted fidelity vs load share, Eq. 3; `predictor="exact"` until a model is trained).
  - [`scim_milq_rl.py`](heuristic/scim_milq_rl.py): SCIM_MILQ_RL, the PPO agent of SCIM MILQ (Cut/Move/Swap/Terminate on an FFD timeslot schedule). Needs a trained policy.
  - [`drlq.py`](heuristic/drlq.py): DRLQ, Nguyen et al., IEEE CLOUD 2024 (Rainbow DQN task placement on the QSimPy env). Needs a trained network.
  - [`notads.py`](heuristic/notads.py): NoTaDS, Bhoumik et al., arXiv:2309.06005 (cut every circuit, ILP placement on noise score under a per-device time bound).
  - [`fitcut.py`](heuristic/fitcut.py): FitCut, Kan et al., QCE 2024 (community-based wire cutting of oversized circuits, Weighted Closest-First scheduling).
  - [`baselines.py`](heuristic/baselines.py): the reference policies the papers compare against: Greedy, Random, RoundRobin, ParallelRoundRobin (QuFlex), BestFidelity (Only-Fid / Oracle), SEF and FDF (QFOR), QuCloudPlus (QuCloud+'s scheduler as QGroup/QuFlex adapt it). Cut&Shoot's own baselines Vanilla, CutOnly and ShotwiseOnly live in `cut_and_shoot.py`.
  - [`qfor.py`](heuristic/qfor.py): QFOR, Nguyen et al., ACM TQC 2026 (PPO, calibrated fidelity vs time reward). Needs a trained policy.
  - [`learning/`](learning/): models, gym environments and checkpoint loading of the learned algorithms.
  - [`qcoem.py`](heuristic/qcoem.py): QCOEM (NSGA-II/III over task-to-QPU assignments + AASF selection, Pham et al., arXiv:2607.25358).
- [`estimators.py`](estimators.py): Calibration-based estimates shared by paper algorithms (compile as the engine does, per-machine processing time).

---

## 2. Adding a New Algorithm in 3 Steps

### Step 1: Implement the Class with `@register_algorithm`

Create `source/algorithm/heuristic/my_algo.py`:

```python
from source.algorithm.registry import register_algorithm
from source.models.job import SchedulerJobInfo
from source.models.machine import MachineCharacteristic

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
run yet (see `heuristic/qfor.py`).

### Step 2: Export in `source/algorithm/heuristic/__init__.py`

```python
from source.algorithm.heuristic.my_algo import MyAlgo

__all__ = [..., "MyAlgo"]
```

### Step 3: Run Immediately

- **Single CLI Run**:
  ```bash
  python run_simulation.py -a MyAlgo
  ```
- **Batch Benchmark**:
  Add `"MyAlgo"` to `batch.algorithms` in your YAML config (for example [`configs/default_batch.yaml`](../../configs/default_batch.yaml)).

---

## 3. Circuit Cutting Helper

Use [`SchedulingCutterHelper`](../flow/schedule/cutting/schedule_cutter_helper.py) within your algorithm for on-demand circuit partitioning:

```python
from source.flow.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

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

Use [`ShotDistributionHelper`](../flow/schedule/shots/shot_split_helper.py) to run one job's shots on several machines. The job is replaced by shard jobs; give each shard its own `assigned_machine` and `dispatch_order`. When every shard succeeds, the engine merges their counts (and, for a cut subcircuit, their QPD results) back under the original job's name, then reconstructs the cut parent as usual.

```python
from source.flow.schedule.shots import ShotDistributionHelper

# Cut first, then distribute shots: shards cannot be cut or split again
if ShotDistributionHelper.can_split(job):
    shards = ShotDistributionHelper.split_shots(job, [700, 324])  # or an int for equal shards
    for (name, shard), machine in zip(shards.items(), ["fake_belem", "fake_bogota"]):
        shard.assigned_machine = machine
        shard.dispatch_order = next_order[machine]
    # Return the shards in place of `job`; returning both is rejected at execution
```

A dependency on the original job waits for all of its shards.
