"""Ravi: utility-based machine choice trading estimated fidelity against queue time.

After Ravi, Smith, Murali & Chong, "Adaptive job and resource management for the growing
quantum cloud" (IEEE QCE 2021, arXiv:2203.13260). Jobs are taken in sequence; each is
compiled for every machine it fits, its fidelity and run time there are predicted, and
it goes to the machine with the highest utility

    U(j, m) = sum_i a_i x_i,   a_i in {-1, 0, +1}                       (Sec. V-C)
    Q_m     = sum of predicted run times E of the jobs queued on m      (Sec. V-B)

Machines without enough qubits are not candidates. Each machine runs its queue one job
at a time. The paper's two baselines are available as `policy`: "only_fid" (highest
predicted fidelity) and "only_wt" (least queue time).

The paper gives the utility only as a signed sum of features and no code; choices:
- Features and signs: +1 x predicted fidelity, -1 x normalised queue time Q_m / Q_max.
  The QoS feature is 0 (the benchmark sets no queue-time limits) and the calibration
  crossover feature is 0 (the simulator has no calibration cycles).
- Normalisation: the paper measures load as a share of the "maximum queuing" time, so
  queue time enters as that share. Q_max defaults to the whole batch run back to back,
  each job on its fastest machine (the longest queue a machine could reach); set
  `max_queue_time` (seconds) to fix it instead. Small batches leave short queues and
  fidelity decides (the paper's low-load regime); long queues shift jobs to idle
  machines (high load).
- Fidelity: the paper fits a regression F = prod(a_i + b_i x_i) on depth, CX errors,
  critical-path CX and readout errors against simulated success probability; its
  coefficients are not published. The quantity it approximates is used directly: the
  product of (1 - calibrated error) over the job compiled for the machine, readout
  included (`estimators.success_probability`).
- Run time E: the paper's regression on batch size, shots and circuit size is replaced
  by the engine's own run time of the job on the machine (`estimators.processing_time`).
- Ties go to the machine listed first. Jobs are taken in arrival, then input, order.

Notation in the code (`execute`, `_utility`):
    U(j, m)         `utility[m]` for the current job
    a_i             `fidelity_coefficient` (+1) and `queue_coefficient` (-1)
    fidelity        the first entry of `estimates[job][m]` (`_estimate`, `estimated_fidelity`)
    E               the second entry: run seconds (`estimators.processing_time`)
    Q_m, Q_max      `queue[m]`, `q_max` (`max_queue_time` fixes it)
"""

from __future__ import annotations

from qsched.algorithms.common import queue_one_at_a_time
from qsched.algorithms.estimators import (
    estimated_fidelity,
    fits,
    processing_time,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic

POLICIES = ("utility", "only_fid", "only_wt")


@register_algorithm("Ravi")
class Ravi:
    """Fidelity vs queue-time utility (Ravi et al., QCE 2021), with its two baselines."""

    def __init__(
        self,
        policy: str = "utility",
        fidelity_coefficient: float = 1.0,
        queue_coefficient: float = -1.0,
        max_queue_time: float | None = None,
    ):
        self.policy = policy.lower()
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got '{policy}'.")
        for name, value in (("fidelity_coefficient", fidelity_coefficient), ("queue_coefficient", queue_coefficient)):
            if value not in (-1, 0, 1):
                raise ValueError(f"{name} must be -1, 0 or +1 (the paper's coefficients), got {value}.")
        if max_queue_time is not None and max_queue_time <= 0:
            raise ValueError(f"max_queue_time must be positive seconds, got {max_queue_time}.")
        self.fidelity_coefficient = float(fidelity_coefficient)
        self.queue_coefficient = float(queue_coefficient)
        self.max_queue_time = max_queue_time
        self.decisions: dict[str, dict] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Send each job, in arrival order, to the machine of highest utility U(j, m)."""
        if not scheduler_job:
            return scheduler_job

        names = sorted(
            scheduler_job,
            key=lambda n: (scheduler_job[n].job_info.arrival_time or 0.0, list(scheduler_job).index(n)),
        )
        estimates = {name: self._estimate(name, scheduler_job[name], machines) for name in names}
        q_max = self.max_queue_time or sum(min(e[1] for e in estimates[n].values()) for n in names) or 1.0

        queue = dict.fromkeys(machines, 0.0)
        assignment: dict[str, str] = {}
        self.decisions = {}
        for name in names:
            options = estimates[name]
            utility = {m: self._utility(fid, queue[m], q_max) for m, (fid, _) in options.items()}
            chosen = max(options, key=lambda m: (utility[m], -list(machines).index(m)))
            assignment[name] = chosen
            self.decisions[name] = {"machine": chosen, "utility": utility, "queue": dict(queue)}
            queue[chosen] += options[chosen][1]

        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job

    @staticmethod
    def _estimate(
        name: str, job: SchedulerJobInfo, machines: dict[str, MachineCharacteristic]
    ) -> dict[str, tuple[float, float]]:
        """(predicted fidelity, run seconds) on every machine the job fits."""
        info = job.job_info
        options: dict[str, tuple[float, float]] = {}
        for machine_name, machine in machines.items():
            if not fits(info, machine):
                continue
            fidelity = estimated_fidelity(info, machine)
            options[machine_name] = (fidelity, processing_time(info, machine))
        if not options:
            raise ValueError(f"Ravi: job '{name}' fits no machine.")
        return options

    def _utility(self, fidelity: float, queue_time: float, q_max: float) -> float:
        if self.policy == "only_fid":
            return fidelity
        if self.policy == "only_wt":
            return -queue_time
        return self.fidelity_coefficient * fidelity + self.queue_coefficient * queue_time / q_max
