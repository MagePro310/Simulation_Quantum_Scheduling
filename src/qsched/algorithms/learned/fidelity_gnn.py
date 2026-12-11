"""FidelityGNN: per-device fidelity predictions traded against load share (Eq. 3).

After Fulginiti et al., "Fidelity-Aware Scheduling of Quantum Circuits on Multi-QPU
Systems" (SFWM @ SC26, arXiv:2609.09980) and its code (github.com/1nnocenzo/
pred-distr-tool, evaluations/pipeline/gnn_device_policy.py). Jobs leave one FIFO queue
in arrival order; each goes to

    d*(c) = argmax_d [ w f_hat(c, d) - (1 - w) s_d ],   s_d = l_d / L (0 while L = 0)   (2), (3)

with l_d the jobs given to d so far in this pass and L their sum. w = 0 is round-robin
(the code skips the predictor and cycles over the devices), w = 1 the fidelity argmax.
Within a device, jobs run in descending predicted fidelity (the code's secondary
order). The code's dry-run dispatches the whole batch in one pass, as here.

Fidelity f_hat comes from `predictor`:
- "gnn": the paper's GNN (`src/qsched/algorithms/learned/ml/fidelity_gnn.py`), from a
  checkpoint at `model_path` trained on this benchmark's devices by
  `experiments/train/fidelity_gnn.py`.
- "exact" (default until a model is trained): the GNN's label itself, Eq. 1, the
  product of (1 - calibrated error) over the job compiled for the device, readout
  included (`estimators.success_probability`). This is the paper's GT-Weighted policy,
  the upper bound the GNN reaches within 0.0034 mean fidelity (Table V).

Choices where the paper or code leaves a value open, or where this environment
differs:
- w = 0.7, the code's default (the paper's best trade-off range is 0.5-0.7).
- Devices are IBM fake backends, not the paper's IQM devices; Eq. 1 is computed on the
  engine's own compilation (optimization level 1) instead of level 2.
- A device the job does not fit is not a candidate (the paper's devices hold every
  circuit); round-robin skips it and moves on. Ties go to the device listed first, as
  Python's max over the code's dict does.
- The code's fidelity threshold (default -inf, admit all) and per-tick batch limit are
  not used: every job is scheduled.
- Execution: one job at a time per device (no multi-programming in the paper).

Notation in the code (`execute`):
    w               `fidelity_weight` (`w`)
    f_hat(c, d)     `self.predictions[name][m]` (`_predict`)
    l_d, L, s_d     `load[m]`, `dispatched` (`total` inside `score`), `share`
    d*(c)           `max(candidates[name], key=score)`
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from qsched.algorithms.common import arrival_order, queue_one_at_a_time
from qsched.algorithms.estimators import (
    estimated_fidelity,
    fits,
    representative_circuit,
)
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.paths import CHECKPOINTS_DIR

if TYPE_CHECKING:  # imported lazily at run time: it loads torch
    from qsched.algorithms.learned.ml.fidelity_gnn import FidelityPredictor

PREDICTORS = ("exact", "gnn")
DEFAULT_MODEL_PATH = CHECKPOINTS_DIR / "FidelityGNN" / "model.pt"


@register_algorithm("FidelityGNN")
class FidelityGNN:
    """Fidelity vs load-share device selection (Fulginiti et al., arXiv:2609.09980)."""

    def __init__(self, fidelity_weight: float = 0.7, predictor: str = "exact", model_path: str | None = None):
        if not 0.0 <= fidelity_weight <= 1.0:
            raise ValueError(f"fidelity_weight must be in [0, 1], got {fidelity_weight}.")
        if predictor not in PREDICTORS:
            raise ValueError(f"predictor must be one of {PREDICTORS}, got '{predictor}'.")
        self.fidelity_weight = float(fidelity_weight)
        self.predictor = predictor
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.predictions: dict[str, dict[str, float]] = {}
        self.assignment: dict[str, str] = {}
        self._model: FidelityPredictor | None = None  # loaded by prepare()

    def prepare(self, machines: dict[str, MachineCharacteristic] | None = None) -> None:
        """Load the GNN (and torch) before scheduling starts when it will be used; the
        schedule phase calls this outside the latency measurement."""
        if self.predictor == "gnn" and self.fidelity_weight > 0.0 and self._model is None:
            from qsched.algorithms.learned.ml.fidelity_gnn import FidelityPredictor

            self._model = FidelityPredictor(self.model_path)

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Send each job, in arrival order, to argmax_d of w f_hat - (1 - w) s_d (Eq. 3)."""
        if not scheduler_job:
            return scheduler_job
        names = arrival_order(scheduler_job)
        candidates: dict[str, list[str]] = {}
        for name in names:
            info = scheduler_job[name].job_info
            candidates[name] = [m for m in machines if fits(info, machines[m])]
            if not candidates[name]:
                raise ValueError(f"FidelityGNN: job '{name}' fits no machine.")

        w = self.fidelity_weight
        assignment: dict[str, str]
        if w == 0.0:
            self.predictions = {}
            assignment = self._round_robin(names, candidates, list(machines))
            order = dict.fromkeys(names, 0.0)
        else:
            self.predictions = self._predict(scheduler_job, machines, names, candidates)
            load = dict.fromkeys(machines, 0)
            assignment = {}
            for dispatched, name in enumerate(names):
                def score(m: str, total: int = dispatched, name: str = name) -> float:
                    share = load[m] / total if total > 0 else 0.0
                    return w * self.predictions[name][m] - (1.0 - w) * share
                chosen = max(candidates[name], key=score)
                assignment[name] = chosen
                load[chosen] += 1
            order = {name: -self.predictions[name][assignment[name]] for name in names}

        self.assignment = assignment
        queued: dict[str, str] = {}
        for machine in machines:
            mine = [n for n in names if assignment[n] == machine]
            for name in sorted(mine, key=lambda n: order[n]):  # stable: FIFO among equals
                queued[name] = machine
        queue_one_at_a_time(scheduler_job, queued)
        return scheduler_job

    @staticmethod
    def _round_robin(names: list[str], candidates: dict[str, list[str]], machine_names: list[str]) -> dict[str, str]:
        assignment: dict[str, str] = {}
        pointer = 0
        for name in names:
            for step in range(len(machine_names)):
                machine = machine_names[(pointer + step) % len(machine_names)]
                if machine in candidates[name]:
                    assignment[name] = machine
                    pointer = (pointer + step + 1) % len(machine_names)
                    break
        return assignment

    def _predict(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
        names: list[str],
        candidates: dict[str, list[str]],
    ) -> dict[str, dict[str, float]]:
        """f_hat(job, machine) on every machine the job fits."""
        if self.predictor == "gnn":
            self.prepare(machines)
            model = self._model
            if model is None:
                raise RuntimeError("FidelityGNN: prepare() did not load the GNN model.")
            missing = sorted(set(machines) - set(model.device_names))
            if missing:
                raise ValueError(f"FidelityGNN: the model at '{self.model_path}' was not trained for {missing}.")
            rows = model.predict([representative_circuit(scheduler_job[n].job_info) for n in names])
            return {name: {m: row[m] for m in candidates[name]} for name, row in zip(names, rows, strict=True)}

        predictions = {}
        for name in names:
            info = scheduler_job[name].job_info
            predictions[name] = {
                m: estimated_fidelity(info, machines[m])
                for m in candidates[name]
            }
        return predictions
