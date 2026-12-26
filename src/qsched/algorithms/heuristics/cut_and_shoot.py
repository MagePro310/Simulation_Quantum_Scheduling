"""Cut&Shoot: circuit cutting combined with shot-wise distribution across QPUs.

After Bisicchia, Bocci, Garcia-Alonso, Murillo & Brogi, "Cut&Shoot: Distributed Execution
of Quantum Circuit Fragments" (IEEE TQE 2026, doi 10.1109/TQE.2026.3675340; extended
version of the IEEE QCE 2024 paper), and its reference implementation
(github.com/di-unipi-socc/Cut-and-Shoot). The pipeline (Sec. III):

1. Cut:   every circuit is cut into fragments; a shot allocation policy (Sec. III-B)
          sets each fragment's shots from the circuit's S.
2. Split: each fragment's shots are spread over the target QPUs. The paper's experiments
          use the uniform policy (equal shares), as here (`fair`).
3. Merge and sew: done by the execution engine. Shards' counts and QPD results are
          concatenated, which is the uniform merge when shares are equal, then the cut
          parent is reconstructed.

Shot allocation policies (Sec. III-B, S shots, F fragments, q_i qubits and g_i two-qubit
gates of fragment i, alpha = 0.8 as in the paper's experiments): multiplier (S each, the
default: every fragment samples as much as the other algorithms' jobs), divider (S/F),
qubit-driven proportional (q_i / sum q * S) and exponential (e^q_i / sum e^q * S), and
2q-gate-driven proportional (alpha g_i / sum g * S + (1 - alpha) S/F) and exponential
(alpha e^g_i / sum e^g * S + (1 - alpha) S/F).

The paper compares against three ablations of the pipeline (Sec. IV), registered here as
baseline policies: Vanilla (no cut, no shot split), CutOnly (cut, all fragments of a
circuit on one QPU) and ShotwiseOnly (no cut, shots split across QPUs).

Adaptations, since this framework schedules a batch of jobs on small QPUs:
- Batch: the paper takes one circuit at a time. Here every circuit is still cut and split on
  its own; that the pieces of several circuits share the machines is this repository's extension.
- Cut type: the paper cuts with PennyLane's automatic wire-cut finder (Lowe et al.),
  fragments of 2..q-1 qubits, 2..q/2+1 fragments. Here SchedulingCutterHelper cuts every
  eligible root circuit into equal pieces up to the largest machine, with the benchmark's
  cut type (gate cuts; LO wire cuts when scheduling.cut_type is wire or auto).
- Placement: the paper runs one circuit on a chosen set of QPUs. Here every fragment's
  shots go to every machine that fits it; jobs queue on each machine in arrival order,
  with a job's fragments kept together, and the engine packs them as capacity allows.
  Without shot splitting a job (or all fragments of a cut job) goes to the least-loaded
  machine that fits it.
- Only the uniform split is implemented; the Hellinger and MISE policies of the
  shot-wise tool need calibration runs, which this static setting lacks.

Notation in the code:
    S, F           `total` (the shots of one subexperiment) and the number of fragments `len(frags)`
    q_i, g_i       `_num_qubits(fragment)`, `_num_2q_gates(fragment)`
    alpha          `TWO_QUBIT_ALPHA` (0.8)
    policies       `FRAGMENT_SHOT_POLICIES`, chosen by `fragment_shot_policy`
    uniform split  `split_policy="fair"` -> `ShotDistributionHelper.split_shots`
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

from qsched.algorithms.registry import register_algorithm
from qsched.core.job import DEFAULT_SHOTS, JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper
from qsched.pipeline.schedule.shots import ShotDistributionHelper
from qsched.utils.timing import num_circuit_runs


def _num_qubits(info: JobInfo) -> int:
    return info.width


def _num_2q_gates(info: JobInfo) -> int:
    return sum(
        1 for instruction in info.require_circuit().data
        if instruction.operation.num_qubits == 2 and instruction.operation.name != "barrier"
    )


# alpha of the 2q-gate-driven policies ("We used alpha = 80% in our experiments")
TWO_QUBIT_ALPHA = 0.8


def _proportional(weights: list[float], total: int) -> list[int]:
    """Shares proportional to weights (truncated to int)."""
    weight_sum = sum(weights)
    if weight_sum <= 0:
        return [total // len(weights)] * len(weights)
    return [int(w / weight_sum * total) for w in weights]


def _exponential(values: list[float], total: int) -> list[int]:
    """Shares proportional to e^value (softmax), shifted for numerical stability."""
    top = max(values)
    return _proportional([math.exp(v - top) for v in values], total)


def _two_qubit_mix(shares: list[int], total: int) -> list[int]:
    """alpha x the 2q-gate share + (1 - alpha) x S / F, so gate-free fragments still run."""
    even = total / len(shares)
    return [int(TWO_QUBIT_ALPHA * share + (1 - TWO_QUBIT_ALPHA) * even) for share in shares]


# Fragment shot allocation policies of Sec. III-B. Each maps (fragments, S) to one shot
# count per fragment.
FRAGMENT_SHOT_POLICIES: dict[str, Callable[[list[JobInfo], int], list[int]]] = {
    # Every fragment gets all of the parent's shots (what every other algorithm does)
    "multiplier": lambda frags, total: [total] * len(frags),
    # The parent's shots are divided equally among fragments
    "divider": lambda frags, total: [total // len(frags)] * len(frags),
    "qubit_proportional": lambda frags, total: _proportional([_num_qubits(f) for f in frags], total),
    "qubit_exponential": lambda frags, total: _exponential([_num_qubits(f) for f in frags], total),
    "2qgates_proportional": lambda frags, total: _two_qubit_mix(
        _proportional([_num_2q_gates(f) for f in frags], total), total),
    "2qgates_exponential": lambda frags, total: _two_qubit_mix(
        _exponential([_num_2q_gates(f) for f in frags], total), total),
}

SPLIT_POLICIES = {"fair"}


@register_algorithm("CutAndShoot")
class CutAndShoot:
    """Cut circuits, then distribute every fragment's shots fairly across machines."""

    def __init__(
        self,
        cut_all: bool = True,
        shot_wise: bool = True,
        fragment_shot_policy: str = "multiplier",
        split_policy: str = "fair",
    ):
        """Configure the Cut&Shoot pipeline.

        Args:
            cut_all: Cut every eligible root circuit (the tool's `cutting` flag). If
                False, only circuits too large for any machine are cut, by PreSchedule.
            shot_wise: Distribute shots across machines (the tool's `shot_wise` flag).
                If False, each job runs whole on the least-loaded machine that fits it.
            fragment_shot_policy: One of FRAGMENT_SHOT_POLICIES. The default,
                "multiplier", keeps each fragment at its parent's shot count, so
                Cut&Shoot samples as much as the other algorithms.
            split_policy: Only "fair" is implemented.
        """
        if fragment_shot_policy not in FRAGMENT_SHOT_POLICIES:
            raise ValueError(
                f"Unknown fragment_shot_policy {fragment_shot_policy!r}; "
                f"choose from {sorted(FRAGMENT_SHOT_POLICIES)}."
            )
        if split_policy not in SPLIT_POLICIES:
            raise ValueError(f"Unknown split_policy {split_policy!r}; choose from {sorted(SPLIT_POLICIES)}.")
        self.cut_all = cut_all
        self.shot_wise = shot_wise
        self.fragment_shot_policy = fragment_shot_policy
        self.split_policy = split_policy

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Build the schedule; returns fragments and shards in place of the jobs they replace."""
        # 1. Cut
        jobs = self._cut(scheduler_job, machines)

        # 2. Allocate shots among each parent's fragments
        self._allocate_fragment_shots(jobs)

        # 3. Split each job's shots across the machines that fit it, and queue the pieces
        return self._split_and_assign(jobs, machines)

    # ------------------------------------------------------------------
    # Stages
    # ------------------------------------------------------------------

    def _cut(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        if not self.cut_all:
            return dict(scheduler_job)
        return SchedulingCutterHelper.cut_jobs(
            jobs=scheduler_job,
            target_qubits=SchedulingCutterHelper.get_max_capacity(machines),
            min_qubits=2,
        )

    def _allocate_fragment_shots(self, jobs: dict[str, SchedulerJobInfo]) -> None:
        """Set each fragment's shots from those its cut gave it, per the fragment shot policy."""
        policy = FRAGMENT_SHOT_POLICIES[self.fragment_shot_policy]
        fragments_by_parent: dict[int, list[JobInfo]] = {}
        for s_job in jobs.values():
            parent = s_job.job_info.parent_job
            if parent is not None:
                fragments_by_parent.setdefault(id(parent), []).append(s_job.job_info)

        for fragments in fragments_by_parent.values():
            total = fragments[0].shots or DEFAULT_SHOTS  # the same for all, set by scheduling.cut_shots
            for fragment, shots in zip(fragments, policy(fragments, total), strict=True):
                fragment.shots = max(int(shots), 1)  # Every fragment must still be sampled

    def _split_and_assign(
        self,
        jobs: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        next_order = dict.fromkeys(machines, 0)
        load = dict.fromkeys(machines, 0.0)  # assigned qubit-shots x circuit runs, for the non-shot-wise mode
        parent_machine: dict[int, str] = {}
        scheduled: dict[str, SchedulerJobInfo] = {}

        for job_name in self._job_order(jobs):
            s_job = jobs[job_name]
            info = s_job.job_info
            qubits = _num_qubits(info)
            eligible = [name for name, m in machines.items() if m.capacity >= qubits]
            if not eligible:
                raise ValueError(f"Job {job_name} ({qubits} qubits) fits no machine.")

            shards_count = min(len(eligible), info.shots or 1)
            if self.shot_wise and shards_count >= 2 and ShotDistributionHelper.can_split(s_job):
                # Fair split: equal shares, the first machines take the remainder
                pieces = ShotDistributionHelper.split_shots(s_job, shards_count)
                # min(machines, shots) shards: with few shots the first machines take them
                placements: Iterable[tuple[tuple[str, SchedulerJobInfo], str]] = zip(
                    pieces.items(), eligible, strict=False
                )
            else:
                # No shot split: the job, or every fragment of its cut parent (the paper's
                # cut-only runs all fragments on one QPU), on the least-loaded machine
                parent = id(info.parent_job) if info.parent_job is not None else None
                if parent is not None and parent in parent_machine and parent_machine[parent] in eligible:
                    target = parent_machine[parent]
                else:
                    target = min(eligible, key=lambda name: load[name])
                if parent is not None:
                    parent_machine.setdefault(parent, target)
                placements = [((job_name, s_job), target)]

            for (name, piece), machine_name in placements:
                piece.assigned_machine = machine_name
                piece.dispatch_order = next_order[machine_name]
                next_order[machine_name] += 1
                load[machine_name] += qubits * (piece.job_info.shots or 0) * num_circuit_runs(info)
                scheduled[name] = piece

        return scheduled

    @staticmethod
    def _job_order(jobs: dict[str, SchedulerJobInfo]) -> list[str]:
        """FIFO by arrival time, keeping each cut parent's fragments together."""
        position = {name: index for index, name in enumerate(jobs)}

        def root_key(name: str) -> tuple[float, int, int]:
            info = jobs[name].job_info
            root = info.parent_job or info
            first = min(
                position[n] for n, j in jobs.items()
                if (j.job_info.parent_job or j.job_info) is root
            )
            return (root.arrival_time or 0, first, position[name])

        return sorted(jobs, key=root_key)


# ----------------------------------------------------------------------------------
# The paper's baselines (Sec. IV): ablations of the pipeline
# ----------------------------------------------------------------------------------

@register_algorithm("Vanilla")
class Vanilla(CutAndShoot):
    """Cut&Shoot's vanilla baseline: each circuit whole on one QPU (no cut, no shot split)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(cut_all=False, shot_wise=False, **kwargs)


@register_algorithm("CutOnly")
class CutOnly(CutAndShoot):
    """Cut&Shoot's cut-only baseline: cut, then all fragments of a circuit on one QPU."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(cut_all=True, shot_wise=False, **kwargs)


@register_algorithm("ShotwiseOnly")
class ShotwiseOnly(CutAndShoot):
    """Cut&Shoot's shotwise-only baseline: no cut, each circuit's shots split across QPUs."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(cut_all=False, shot_wise=True, **kwargs)
