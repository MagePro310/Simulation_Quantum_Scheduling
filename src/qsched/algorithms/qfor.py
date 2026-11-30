"""QFOR: a PPO agent places each task on a QNode, trading calibrated fidelity against time.

After Nguyen, Usman & Buyya, "QFOR" (ACM Transactions on Quantum Computing 2026,
arXiv:2508.04974). The environment, its Eq. (3)-(8) estimates and the Eq. (17) reward
are in `src/qsched/algorithms/learning/qfor.py`, the placement loop (shared with DRLQ, same
authors, both on QSimPy) in `placement_env.py`.

Each task, in arrival order, goes to the QNode the trained policy picks (deterministic
action). A QNode that cannot hold the task is a failure (P_fail) and the task returns
to the back of the queue. Each QNode runs its tasks one at a time in placement order;
no multi-programming or cutting (the paper's future work).

Choices where the paper leaves a value open, or where this environment differs:
- beta = 0.5, one of the paper's two settings (1.0 favours fidelity more).
- Estimates on the job compiled exactly as the engine compiles it (optimization
  level 1; the paper transpiles at level 3). F uses gate errors only (Eq. 3, no
  readout); T_exec = shots x critical-path gate time (Eq. 8), x the subexperiment
  count of a cut subcircuit.
- A task still rejected after `max_attempts` (10) tries goes to the fitting QNode that
  frees up first, listed in `forced`, so every job runs.
- PPO (the paper: RLlib with lr 1e-4, gamma 0.9, lambda 0.95, clip 0.3, entropy 0.01,
  batch 180, otherwise RLlib defaults) is trained by `experiments/train/qfor.py`;
  without a policy at `model_path` the algorithm stops with an error.
"""

from __future__ import annotations

from pathlib import Path

from qsched.algorithms.common import queue_one_at_a_time
from qsched.algorithms.estimators import (
    DEFAULT_SHOTS,
    UNCALIBRATED_LAYER_TIME,
    compile_alone,
    critical_path_gate_time,
    fits,
    gate_counts,
    is_calibrated,
    mean_durations,
    mean_gate_errors,
    representative_circuit,
    success_probability,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.utils.timing import num_circuit_runs
from qsched.paths import CHECKPOINTS_DIR

DEFAULT_MODEL_PATH = CHECKPOINTS_DIR / "QFOR" / "model.zip"


@register_algorithm("QFOR")
class QFOR:
    """Fidelity-aware PPO orchestration (Nguyen et al., ACM TQC 2026)."""

    def __init__(self, model_path: str | None = None, beta: float = 0.5, max_attempts: int = 10):
        if beta < 0 or max_attempts < 0:
            raise ValueError("beta and max_attempts must be >= 0.")
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.env_params = {"beta": float(beta), "max_attempts": int(max_attempts)}
        self.forced: list[str] = []
        self.attempts: dict[str, int] = {}
        self._policy = None  # (act, max_machines), loaded by prepare()

    def prepare(self, machines: dict[str, MachineCharacteristic] | None = None) -> None:
        """Load the trained policy (and torch / SB3) before scheduling starts; the schedule
        phase calls this outside the latency measurement."""
        if self._policy is None:
            from qsched.algorithms.learning.qfor import load_policy

            self._policy = load_policy(self.model_path)

    def make_env(self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic],
                 max_machines: int = 6):
        """The placement episode for this batch (also what a training script steps through)."""
        from qsched.algorithms.learning.placement_env import PlacementTask
        from qsched.algorithms.learning.qfor import QFOREnv

        self._names = sorted(
            scheduler_job,
            key=lambda n: (scheduler_job[n].job_information.arrival_time or 0.0, list(scheduler_job).index(n)),
        )
        self._machine_names = list(machines)
        nodes = []
        for m in self._machine_names:
            machine = machines[m]
            if is_calibrated(machine):
                target = machine.quantum_machine.target
                (e1, e2), (d1, d2, _) = mean_gate_errors(target), mean_durations(target)
            else:
                e1 = e2 = d1 = d2 = 0.0
            nodes.append({"qubits": machine.capacity, "e1": e1, "e2": e2, "d1": d1, "d2": d2})

        tasks = []
        for name in self._names:
            info = scheduler_job[name].job_information
            circuit = representative_circuit(info)
            shots, runs = info.shots or DEFAULT_SHOTS, num_circuit_runs(info)
            exec_time, fidelity, counts = [], [], []
            for m in self._machine_names:
                machine = machines[m]
                if not fits(info, machine):
                    exec_time.append(None)
                    fidelity.append(None)
                    counts.append((0, 0))
                elif is_calibrated(machine):
                    compiled = compile_alone(info, machine)
                    target = machine.quantum_machine.target
                    exec_time.append(shots * critical_path_gate_time(compiled, target) * runs)
                    fidelity.append(success_probability(compiled, target, include_readout=False))
                    counts.append(gate_counts(compiled))
                else:
                    exec_time.append(shots * max(circuit.depth(), 1) * UNCALIBRATED_LAYER_TIME * runs)
                    fidelity.append(1.0)
                    counts.append(gate_counts(circuit))
            if all(t is None for t in exec_time):
                raise ValueError(f"QFOR: job '{name}' fits no machine.")
            g1, g2 = gate_counts(circuit)
            data = {
                "qubits": circuit.num_qubits, "depth": circuit.depth(), "g1": g1, "g2": g2,
                "measurements": circuit.count_ops().get("measure", 0),
                "fidelity": fidelity, "compiled_counts": counts,
            }
            tasks.append(PlacementTask(name, exec_time, data))
        return QFOREnv(tasks, nodes, max_machines=max_machines, **self.env_params)

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        if not scheduler_job:
            return scheduler_job
        from qsched.algorithms.learning.placement_env import run_policy

        self.prepare(machines)
        act, max_machines = self._policy
        env = self.make_env(scheduler_job, machines, max_machines)
        self.forced = run_policy(env, act)
        self.attempts = {env.tasks[i].name: env.attempts[i] for i in range(len(env.tasks))}
        assignment = {env.tasks[task].name: self._machine_names[machine] for task, machine, _, _ in env.placements}
        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job
