"""Rebuild a cut circuit's output distribution from its subcircuits and score it.

    subcircuit QPD results --(qiskit-addon-cutting)--> <Z...Z> expectation values
        --(inverse Walsh-Hadamard)--> probabilities P(x) over every qubit
        --(project onto the parent's measured clbits)--> reconstructed expected counts
        --(compare with the exact ideal counts)--> fidelity, TVD, overlap

The inverse transform is a direct O(4^n) sum over the parent's n qubits, which bounds
how large a cut circuit can be.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from qiskit_addon_cutting import reconstruct_expectation_values

from qsched.core.job import Counts
from qsched.utils.fidelity import compute_hellinger_fidelity
from qsched.utils.ideal_distribution import (
    UnsupportedIdealCircuit,
    ideal_counts,
    measurement_map,
    project_to_clbits,
)
from qsched.utils.seeding import derive_seed

if TYPE_CHECKING:
    from qsched.pipeline.schedule.cutting.cutter_pipeline import CuttingContext


class CircuitReconstructor:
    """Reconstruct output bitstring probabilities from cutting subexperiments and evaluate fidelity."""

    @staticmethod
    def reconstruct_distribution(
        cutting_context: CuttingContext,
        shots: int = 8192,
        seed: int = 0,
    ) -> tuple[Counts, Counts, float, float, float]:
        """Reconstruct the cut circuit's output distribution and compare it with the exact ideal one.

        Both distributions are keyed by the parent circuit's own classical bits, with
        its own qubit -> clbit mapping (clbit 0 rightmost), exactly like an uncut job's:
        the reconstruction covers every qubit, so it is projected onto the measured ones
        (unmeasured qubits such as an ancilla are marginalised out). The ideal side is
        `ideal_counts` of the parent circuit, the reference uncut jobs use. Only if the
        parent's measurements can't be read (non-terminal ones) does the comparison fall
        back to every qubit, against the unmeasured circuit with measure_all().

        Returns:
            Tuple of:
            - uncut_counts: Exact ideal distribution of the parent circuit, as expected counts for `shots`.
            - reconstructed_counts: Reconstructed distribution as expected counts for `shots` (floats, not rounded).
            - fidelity: Hellinger fidelity score in [0.0, 1.0].
            - tvd: Total Variation Distance in [0.0, 1.0].
            - statistical_overlap: Statistical overlap sum_x min(p_u(x), p_r(x)) = 1 - TVD.
        """
        # 1. Expectation values of every Pauli Z string, from the subcircuit results
        expvals = np.array(
            reconstruct_expectation_values(
                cutting_context.sub_results,
                cutting_context.coefficients,
                cutting_context.subobservables,
            )
        )

        # 2. Probabilities of every bitstring over all of the parent's qubits
        num_qubits = cutting_context.clean_circuit.num_qubits
        reconstructed_probs = _probabilities_from_z_expectations(
            expvals, cutting_context.all_z_strings, num_qubits
        )

        # 3. Ideal reference; both sides keyed by the parent's own clbits
        reconstructed_probs, uncut_counts = _align_with_ideal(
            cutting_context, reconstructed_probs, num_qubits, shots, seed
        )
        # Expected counts, unrounded like the ideal side: rounding p * shots could zero
        # every key (few shots, many outcomes) and make the fidelity undefined
        reconstructed_counts: Counts = {key: p * shots for key, p in reconstructed_probs.items()}

        # 4. Metrics
        keys = sorted(set(reconstructed_probs) | set(uncut_counts))
        uncut_probs = np.array([uncut_counts.get(k, 0) / shots for k in keys])
        recon_probs = np.array([reconstructed_probs.get(k, 0.0) for k in keys])
        tvd = float(0.5 * np.sum(np.abs(uncut_probs - recon_probs)))
        h_fidelity = compute_hellinger_fidelity(uncut_counts, reconstructed_counts)
        statistical_overlap = float(np.sum(np.minimum(uncut_probs, recon_probs)))

        return uncut_counts, reconstructed_counts, h_fidelity, tvd, statistical_overlap


def _probabilities_from_z_expectations(
    expvals: np.ndarray, all_z_strings: list[str], num_qubits: int
) -> dict[str, float]:
    """P(x) = 2^-n * sum_s (-1)^(x.s) <Z^s>, clipped at 0 and renormalised.

    Quasi-probability sampling noise can make some P(x) negative; those are clipped.
    Bitstrings are written with qubit 0 rightmost, as the Z strings are (Qiskit's
    Pauli label order), which is what project_to_clbits expects.
    """
    bitstrings = [bin(i)[2:].zfill(num_qubits) for i in range(2**num_qubits)]

    probs = []
    for x_int in range(2**num_qubits):
        x_bits = [(x_int >> ((num_qubits - 1) - i)) & 1 for i in range(num_qubits)]
        prob_x = 0
        for idx, s in enumerate(all_z_strings):
            s_bits = [1 if c == "Z" else 0 for c in s]
            parity = sum(xb * sb for xb, sb in zip(x_bits, s_bits, strict=True)) % 2
            prob_x += (-1) ** parity * expvals[idx]
        probs.append(prob_x / float(2**num_qubits))

    clipped = np.clip(np.array(probs), 0, None)
    total = np.sum(clipped)
    normalised = clipped / total if total > 0 else np.ones(len(bitstrings)) / len(bitstrings)
    return {bs: float(normalised[i]) for i, bs in enumerate(bitstrings)}


def _align_with_ideal(
    cutting_context: CuttingContext, reconstructed_probs: dict[str, float], num_qubits: int, shots: int, seed: int
) -> tuple[dict[str, float], Counts]:
    """Return (reconstruction projected onto the parent's clbits, the parent's ideal counts).

    Falls back to every qubit, against the clean circuit with measure_all(), when the
    parent's measurements can't be read (non-terminal ones).
    """
    parent = cutting_context.parent_job
    baseline_seed = derive_seed(seed, "reconstruction", parent.job_name or "")
    probs = reconstructed_probs
    try:
        clbit_map, width = measurement_map(parent.circuit)
        probs = project_to_clbits(reconstructed_probs, num_qubits, clbit_map, width)
        return probs, ideal_counts(parent.circuit, shots, seed=baseline_seed)
    except UnsupportedIdealCircuit:
        qc_uncut = cutting_context.clean_circuit.copy()
        qc_uncut.measure_all()
        return probs, ideal_counts(qc_uncut, shots, seed=baseline_seed)
