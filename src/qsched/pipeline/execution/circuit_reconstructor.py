"""Rebuild a cut circuit's output distribution from its subcircuits and score it.

    subcircuit QPD results --(QPD coefficients)--> <Z...Z> expectation values
        --(inverse Walsh-Hadamard)--> probabilities P(x) over every qubit
        --(project onto the parent's measured clbits)--> reconstructed expected counts
        --(compare with the exact ideal counts)--> fidelity, TVD, overlap

Both steps use the fast Walsh-Hadamard transform. The 2^n Z strings of the parent's n qubits
still bound how large a cut circuit can be.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from qiskit.primitives.containers import DataBin, PrimitiveResult
from qiskit.quantum_info import PauliList
from qiskit_addon_cutting.utils.observable_grouping import ObservableCollection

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
        expvals = _reconstruct_z_expectations(cutting_context)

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


def _walsh_hadamard(values: np.ndarray) -> np.ndarray:
    """out[s] = sum_x (-1)^popcount(x & s) values[x], for a length that is a power of 2."""
    out = np.asarray(values, dtype=float)
    step = 1
    while step < len(out):
        pairs = out.reshape(-1, 2, step)
        out = np.stack((pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]), axis=1).reshape(-1)
        step *= 2
    return out


def _reconstruct_z_expectations(cutting_context: CuttingContext) -> np.ndarray:
    """<Z^s> of the parent for every Z string: sum over QPD terms of coefficient x product over subcircuits.

    The same values as qiskit-addon-cutting's reconstruct_expectation_values, which loops in
    Python over every shot and observable of every term (seconds to minutes per cut job).
    """
    coefficients = np.array([weight for weight, _ in cutting_context.coefficients])
    product = np.ones((len(coefficients), len(cutting_context.all_z_strings)))
    for label, observables in cutting_context.subobservables.items():
        result = cutting_context.sub_results[label]
        if len(result) != len(coefficients):
            raise ValueError(f"Subcircuit {label} has {len(result)} results for {len(coefficients)} QPD terms.")
        product *= _term_expectations(result, observables)
    return coefficients @ product


def _term_expectations(result: PrimitiveResult, observables: PauliList) -> np.ndarray:
    """[term, observable] -> mean over the term's shots of (QPD sign) x (observable's outcome)."""
    collection = ObservableCollection(observables)
    (group,) = collection.groups  # strings of Z and I all commute, so one circuit measures them all
    masks = [group.pauli_bitmasks[collection.lookup[observable][0][1]] for observable in observables]
    return np.array([_signed_z_means(pub.data)[masks] for pub in result])


def _signed_z_means(data: DataBin) -> np.ndarray:
    """mask -> mean of (-1)^(parity of the QPD bits + parity of the observable bits in mask)."""
    measured = data.observable_measurements
    outcomes = np.zeros(measured.num_shots, dtype=np.int64)
    for byte in np.moveaxis(measured.array, -1, 0):  # most significant byte first
        outcomes = (outcomes << 8) | byte
    signs = 1 - 2 * (data.qpd_measurements.bitcount() % 2).astype(float)
    histogram = np.bincount(outcomes, weights=signs, minlength=2**measured.num_bits)
    return _walsh_hadamard(histogram) / measured.num_shots


def _probabilities_from_z_expectations(
    expvals: np.ndarray, all_z_strings: list[str], num_qubits: int
) -> dict[str, float]:
    """P(x) = 2^-n * sum_s (-1)^(x.s) <Z^s>, clipped at 0 and renormalised.

    Quasi-probability sampling noise can make some P(x) negative; those are clipped.
    Bitstrings are written with qubit 0 rightmost, as the Z strings are (Qiskit's
    Pauli label order), which is what project_to_clbits expects.
    """
    bitstrings = [bin(i)[2:].zfill(num_qubits) for i in range(2**num_qubits)]

    by_mask = np.zeros(2**num_qubits)
    by_mask[[int(s.replace("I", "0").replace("Z", "1"), 2) for s in all_z_strings]] = expvals
    clipped = np.clip(_walsh_hadamard(by_mask) / 2**num_qubits, 0, None)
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
