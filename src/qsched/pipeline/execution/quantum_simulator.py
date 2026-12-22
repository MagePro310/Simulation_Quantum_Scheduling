"""Quantum simulator execution."""

from qsched.core.execution import BatchCounts, PreparedBatch
from qsched.core.machine import MachineCharacteristic
from qsched.log import get_logger
from qsched.pipeline.execution.crosstalk import apply_crosstalk, noisy_simulator

logger = get_logger(__name__)


class QuantumExecutor:
    """Execute quantum circuits on simulator."""

    @staticmethod
    def max_shots(machine: MachineCharacteristic) -> int | None:
        """Return backend shot limit if available."""
        backend = machine.quantum_machine
        shots = getattr(backend, "max_shots", None) or getattr(getattr(backend, "configuration", lambda: None)(), "max_shots", None)
        return int(shots) if shots and isinstance(shots, (int, float)) and shots > 0 else None

    def execute_batch(
        self,
        machine: MachineCharacteristic,
        prepared_batch: PreparedBatch,
        shots: int,
        *,
        seed: int,
    ) -> BatchCounts:
        """Run the transpiled composite circuit on the backend's noisy simulator, with
        conditional crosstalk channels added (pipeline/execution/crosstalk.py).

        Only the noisy counts are sampled. The ideal reference is exact and computed
        per job from its own circuit (BatchExecutor), so distribution_no_noise is empty.
        """
        backend = machine.quantum_machine
        circuit, exposed, two_qubit = apply_crosstalk(
            prepared_batch.transpiled_circuit, backend, machine.crosstalk_factor
        )
        noisy_result = noisy_simulator(backend).run(circuit, shots=shots, seed_simulator=seed).result()
        if not noisy_result.success:
            # As in batch_executor._sample_runs: Aer's gate fusion fails on some circuits
            # with many crosstalk channels; only those are simulated again without it
            logger.warning(
                "Aer failed a %d-qubit circuit (%s); simulating it again without gate fusion",
                circuit.num_qubits, noisy_result.results[0].status,
            )
            noisy_result = noisy_simulator(backend, fusion=False).run(
                circuit, shots=shots, seed_simulator=seed
            ).result()

        return BatchCounts(
            distribution_no_noise={},
            distribution_with_noise=dict(noisy_result.get_counts()),
            crosstalk_exposed_gates=exposed,
            two_qubit_gates=two_qubit,
        )
