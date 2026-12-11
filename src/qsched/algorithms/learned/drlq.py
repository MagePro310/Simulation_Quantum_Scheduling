"""DRLQ: a Rainbow DQN agent places each task on a QNode.

After Nguyen, Usman & Buyya, "DRLQ: A Deep Reinforcement Learning-based Task Placement
for Quantum Cloud Computing" (IEEE CLOUD 2024, arXiv:2407.02748), on the QSimPy
environment its authors released (github.com/Cloudslab/qsimpy). The paper's own agent
code is not public. Environment, reward and network are in
`src/qsched/algorithms/learned/ml/drlq.py`; the placement loop in `placement_env.py`.

Each task, in arrival order, goes to the QNode the trained network rates highest. A
QNode that cannot hold the task counts as a rescheduling attempt and the task returns
to the back of the queue (QSimPy). Each QNode runs its tasks one at a time in
placement order (constraint C2).

Choices where the paper leaves a value open, or where this environment differs:
- Offline batch: every task arrives at t = 0, so the arrival-time feature is 0 and a
  rescheduled task's completion time is its waiting plus execution time (Eq. 1; QSimPy
  also adds 1 s per rescheduling, which the paper's Eq. 12 does not).
- D1CPS (depth-1 circuit layers per second) of a fake backend: 1 / (mean two-qubit
  gate + mean measurement duration + rep_delay), a depth-1 circuit run shot after shot;
  layers are the depth of the job compiled for the QNode, as QSimPy transpiles per
  QNode. A cut subcircuit's time is multiplied by its subexperiment count.
- A task still rejected after `max_attempts` (10) tries goes to the fitting QNode that
  frees up first (the paper's Greedy baseline), listed in `forced`, so every job runs.
- One trained network per cluster size, as QSimPy trains for its fixed QNodes
  (`experiments/train/drlq.py`). `model_path` is a directory (default checkpoints/DRLQ/), and a
  cluster of N machines loads machines_<N>/model.pt. A path to a .pt file loads that
  network for every cluster up to its size (padding QNodes have no qubits). Without a
  checkpoint the algorithm stops with an error.

Notation in the code: see `ml/drlq.py`, where the environment and its equations live.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from qsched.algorithms.common import arrival_order
from qsched.algorithms.estimators import (
    DEFAULT_SHOTS,
    UNCALIBRATED_LAYER_TIME,
    compile_alone,
    fits,
    is_calibrated,
    mean_durations,
    representative_circuit,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.paths import CHECKPOINTS_DIR
from qsched.utils.timing import num_circuit_runs

if TYPE_CHECKING:
    from qsched.algorithms.learned.ml.drlq import DRLQEnv
    from qsched.algorithms.learned.ml.placement_env import Policy

DEFAULT_MODEL_PATH = CHECKPOINTS_DIR / "DRLQ"


def checkpoint_for(model_path: Path, num_machines: int) -> Path:
    """A .pt file as given; a directory's network for this cluster size."""
    if model_path.suffix == ".pt":
        return model_path
    return model_path / f"machines_{num_machines}" / "model.pt"


def d1cps(machine: MachineCharacteristic) -> float:
    """Depth-1 circuit layers per second: one two-qubit layer plus readout, then rep_delay."""
    rep_delay = machine.rep_delay
    assert rep_delay is not None  # MachineCharacteristic.__post_init__ always sets it
    if not is_calibrated(machine):
        return 1.0 / (UNCALIBRATED_LAYER_TIME + rep_delay)
    _, two, measure = mean_durations(machine.quantum_machine.target)
    return 1.0 / (two + measure + rep_delay)


@register_algorithm("DRLQ")
class DRLQ:
    """Rainbow DQN task placement (Nguyen et al., IEEE CLOUD 2024)."""

    def __init__(self, model_path: str | None = None, max_attempts: int = 10, delta: float = -10.0, alpha: float = 0.1):
        if max_attempts < 0:
            raise ValueError(f"max_attempts must be >= 0, got {max_attempts}.")
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.max_attempts, self.delta, self.alpha = int(max_attempts), float(delta), float(alpha)
        self.forced: list[str] = []
        self.attempts: dict[str, int] = {}
        self._policies: dict[int, Policy] = {}  # cluster size -> (act, max_machines), loaded by prepare()

    def prepare(self, machines: dict[str, MachineCharacteristic]) -> None:
        """Load the network for this cluster size (and torch) before scheduling starts; the
        schedule phase calls this outside the latency measurement."""
        if len(machines) not in self._policies:
            from qsched.algorithms.learned.ml.drlq import load_policy

            self._policies[len(machines)] = load_policy(checkpoint_for(self.model_path, len(machines)))

    def make_env(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic],
                 max_machines: int = 6) -> DRLQEnv:
        """The placement episode for this batch (also what a training script steps through)."""
        from qsched.algorithms.learned.ml.drlq import DRLQEnv
        from qsched.algorithms.learned.ml.placement_env import PlacementTask

        self._names = arrival_order(scheduler_job)
        self._machine_names = list(machines)
        speeds = [d1cps(machines[m]) for m in self._machine_names]
        tasks = []
        for name in self._names:
            info = scheduler_job[name].job_info
            shots, runs = info.shots or DEFAULT_SHOTS, num_circuit_runs(info)
            exec_time: list[float | None] = []
            for m, speed in zip(self._machine_names, speeds, strict=True):
                machine = machines[m]
                if not fits(info, machine):
                    exec_time.append(None)
                    continue
                circuit = compile_alone(info, machine) if is_calibrated(machine) else representative_circuit(info)
                exec_time.append(max(circuit.depth(), 1) * shots / speed * runs)
            if all(t is None for t in exec_time):
                raise ValueError(f"DRLQ: job '{name}' fits no machine.")
            data = {"qubits": representative_circuit(info).num_qubits, "layers": representative_circuit(info).depth()}
            tasks.append(PlacementTask(name, exec_time, data))
        nodes = [(machines[m].capacity, s) for m, s in zip(self._machine_names, speeds, strict=True)]
        return DRLQEnv(tasks, nodes, max_machines=max_machines, max_attempts=self.max_attempts, delta=self.delta,
                       alpha=self.alpha)

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Place every task with the trained Rainbow network and queue each QNode's tasks in order."""
        if not scheduler_job:
            return scheduler_job
        from qsched.algorithms.learned.ml.placement_env import schedule_with_policy

        self.prepare(machines)
        act, max_machines = self._policies[len(machines)]
        env = self.make_env(scheduler_job, machines, max_machines)
        self.forced, self.attempts = schedule_with_policy(env, act, self._machine_names, scheduler_job)
        return scheduler_job
