"""The layout strategy: a swappable execution component (ExecutionPhase lists the others)."""

from __future__ import annotations

from qiskit.providers import BackendV2

from qsched.core.job import JobInfo
from qsched.pipeline.execution.circuit_composer import InitialLayout


class LayoutStrategy:
    """Physical qubit layout of each batch; this default leaves it to Qiskit's pass manager (Sabre/VF2).

    Subclass it to place batches yourself (e.g. crosstalk-mitigating or subgraph
    partitioning layouts).
    """

    def get_initial_layout(
        self,
        backend: BackendV2,
        jobs: dict[str, JobInfo],
    ) -> InitialLayout:
        """Physical qubit mapping, or None for Qiskit's default heuristic (what this base returns).

        Called on both execution paths for every batch whose qubits the scheduling algorithm
        did not place itself (`SchedulerJobInfo.initial_layout`). Layout indices refer to the
        composite circuit's virtual qubits: on the standard path, jobs in `jobs`
        order; on the joint path, cut subcircuits first, then uncut jobs, each group
        in `jobs` order (see CircuitPreparation).
        """
        return None
