"""QCRAFT Scheduler-Shotwise: shots split over the QPUs, then AL-FIFO batches on each of them.

After Bisicchia, Alvarado-Valiente, Romero-Alvarez, Garcia-Alonso, Murillo & Brogi, "Maximizing
quantum hardware utilization via multiprogramming circuits and shot-wise distribution"
(Information and Software Technology 191, 2026, 108005, doi 10.1016/j.infsof.2025.108005; code
github.com/Qcraft-UEx/QCRAFT-Scheduler-Shotwise). The pipeline (Sec. 3):

1. The Quantum Executor splits every circuit's shots over the QPUs, uniformly in the paper's
   experiments, and sends each part to that QPU's queue (`ShotwiseOnly`, whose code this uses).
2. The QCRAFT Scheduler combines the circuits of a queue into one "envelope" circuit by AL-FIFO
   (At Least First-In First-Out): the first circuit is always taken, then the queue is read to its
   end and every circuit that still fits the QPU is appended (the code's `send`, in
   QCRAFT-Scheduler/scheduler_policies.py).
3. The parts' results are merged with equal weights, by the execution engine.

Choices where the paper leaves something open or assumes a setting this benchmark lacks:
- Batch: the code sends an envelope when a timer fires or enough qubits wait. Here every circuit is
  in the queues before anything runs, so each queue is cut into envelopes from its head to its end.
- An envelope is one job of its QPU, so the next one starts when all of its circuits are done.
  `ShotwiseOnly` differs in this step only: it leaves its queue to the engine, whose
  `scheduling.queue_policy` decides whether a job may pass one that does not fit yet.
- Circuits larger than every QPU arrive cut by PreSchedule, as for every algorithm; the paper
  has none. Their subcircuits' shots are split like any circuit's.
- The qubits of an envelope are left to Qiskit, as in the code: no buffer between circuits.
- The paper's second policy, Replica-based scheduling (copies of a circuit fill the idle
  qubits), is left out: neither the paper nor the code says which circuits are copied or how often.

Notation in the code:
    envelope    one batch of `al_fifo`
"""

from __future__ import annotations

from qsched.algorithms.common import queue_batches
from qsched.algorithms.heuristics.cut_and_shoot import ShotwiseOnly
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic


def al_fifo(queue: list[str], widths: dict[str, int], capacity: int) -> list[list[str]]:
    """Cut a queue into envelopes: each takes the head and, in queue order, whatever still fits."""
    envelopes = []
    waiting = list(queue)
    while waiting:
        envelope, left, free = [waiting[0]], [], capacity - widths[waiting[0]]
        for name in waiting[1:]:
            if widths[name] <= free:
                envelope.append(name)
                free -= widths[name]
            else:
                left.append(name)
        envelopes.append(envelope)
        waiting = left
    return envelopes


@register_algorithm("QCRAFT_Shotwise")
class QCRAFT_Shotwise(ShotwiseOnly):
    """Every circuit's shots split evenly over the QPUs, whose queues run in AL-FIFO envelopes."""

    def __init__(self) -> None:
        super().__init__()

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Split the shots, then batch each machine's queue; returns shards in place of split jobs."""
        schedule = super().execute(scheduler_job, machines)
        widths = {name: job.job_info.width for name, job in schedule.items()}
        for machine_name, machine in machines.items():
            # `schedule` lists every machine's jobs in queue order
            queue = [name for name, job in schedule.items() if job.assigned_machine == machine_name]
            queue_batches(schedule, machine_name, al_fifo(queue, widths, machine.usable_qubits))
        return schedule
