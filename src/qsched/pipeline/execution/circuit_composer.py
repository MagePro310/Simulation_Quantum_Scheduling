"""Circuit preparation: compose quantum circuits for multi-programming and circuit cutting.

Provides two distinct circuit composition strategies:
1. Standard Multi-programming (prepare_batch):
   Composes independent, uncut circuits onto disjoint qubit/clbit registers on a single QPU.
2. True Joint Execution (compose_joint_cutting_batch):
   Composes cut subcircuits (with QPD subexperiments and observable classical registers)
   alongside uncut circuits, aligning multi-variant runs onto unified quantum registers.
"""

from dataclasses import dataclass

import numpy as np
from qiskit.circuit import ClassicalRegister, QuantumCircuit, QuantumRegister, Qubit
from qiskit.transpiler import Layout, PassManager, generate_preset_pass_manager

from qsched.core.execution import PreparedBatch
from qsched.core.job import JobInfo
from qsched.core.machine import MachineCharacteristic

# What a LayoutStrategy may return: physical qubits in virtual-qubit order, a virtual
# qubit -> physical qubit map, a Qiskit Layout, or None to let the transpiler choose
type InitialLayout = list[int] | dict[Qubit, int] | Layout | None


@dataclass(frozen=True)
class SubcircuitRegisters:
    """Where one cut subcircuit's bits sit in the joint circuits of a batch."""

    obs: str  # Observable register name
    qpd: str | None  # QPD register name (None when the variant has no QPD bits)
    num_variants: int  # Subexperiments of this subcircuit (its pubs in the result)


@dataclass(frozen=True)
class UncutRegisters:
    """Where one uncut circuit's measurements sit in joint circuit 0 of a batch."""

    meas: str  # Measurement register name


type RegisterMeta = SubcircuitRegisters | UncutRegisters


def build_pass_manager(
    machine: MachineCharacteristic,
    *,
    seed: int,
    initial_layout: InitialLayout = None,
) -> PassManager:
    """The one compilation used by both batch paths.

    The machine's optimization_level (execution.optimization_level, 1 by default) with
    ALAP scheduling: idle periods become explicit delays, which the backend noise model
    turns into relaxation errors, and the circuit's duration is read from the same
    schedule on both paths. `initial_layout` comes from the scheduling algorithm or the
    execution phase's LayoutStrategy (None lets Qiskit choose).
    """
    return generate_preset_pass_manager(
        optimization_level=machine.optimization_level,
        backend=machine.quantum_machine,
        seed_transpiler=seed,
        scheduling_method="alap",
        initial_layout=initial_layout,
    )


def compile_joint_circuits(
    machine: MachineCharacteristic,
    circuits: list[QuantumCircuit],
    *,
    seed: int,
    initial_layout: InitialLayout = None,
) -> list[QuantumCircuit]:
    """Compile the joint circuits of a batch, all of them with the batch's one layout.

    Uncut jobs run in the first joint circuit only, on its last qubits, so the later circuits
    are narrower: they take the part of a layout list that covers their qubits.
    """
    if not isinstance(initial_layout, list):
        return build_pass_manager(machine, seed=seed, initial_layout=initial_layout).run(circuits)
    managers = {
        width: build_pass_manager(machine, seed=seed, initial_layout=initial_layout[:width])
        for width in {circuit.num_qubits for circuit in circuits}
    }
    return [managers[circuit.num_qubits].run(circuit) for circuit in circuits]


def merge_identical(circuits: list[QuantumCircuit]) -> tuple[list[QuantumCircuit], list[int]]:
    """(the different circuits, for every input circuit the index of its copy among them).

    Several QPD terms ask a subcircuit for the same circuit: cutting a CNOT has 6 terms but
    5 different circuits on each side, since two terms measure this side and differ only on
    the other. The engine still charges one run per term; this only saves simulation work.
    """
    position: dict[tuple, int] = {}
    unique: list[QuantumCircuit] = []
    index = []
    for circuit in circuits:
        key = _circuit_key(circuit)
        if key not in position:
            position[key] = len(unique)
            unique.append(circuit)
        index.append(position[key])
    return unique, index


def _circuit_key(circuit: QuantumCircuit) -> tuple:
    """Equal only for identical circuits of one batch (same registers, gates and bits)."""
    return tuple((creg.name, creg.size) for creg in circuit.cregs), tuple(
        (
            instruction.operation.name,
            tuple(_param_key(p) for p in instruction.operation.params),
            tuple(circuit.find_bit(q).index for q in instruction.qubits),
            tuple(circuit.find_bit(c).index for c in instruction.clbits),
        )
        for instruction in circuit.data
    )


def _param_key(param: object) -> object:
    """A hashable stand-in for a gate parameter; an unknown type only equals itself."""
    if isinstance(param, np.ndarray):
        return param.shape, param.tobytes()
    return param if isinstance(param, int | float | complex | str) else id(param)


class CircuitPreparation:
    """Compose individual circuits and transpile for quantum backend."""

    # =========================================================================
    # Strategy 1: Standard Multi-Programming (Uncut Circuits)
    # =========================================================================

    def prepare_batch(
        self,
        machine: MachineCharacteristic,
        jobs: dict[str, JobInfo],
        *,
        seed: int,
        initial_layout: InitialLayout = None,
    ) -> PreparedBatch:
        """Compose independent circuits onto disjoint qubit ranges and transpile for backend.

        Args:
            machine: Quantum machine specification with target backend.
            jobs: Dictionary of uncut JobInfo objects to pack together, in qubit order.
            seed: Random seed for transpiler reproducibility.
            initial_layout: Physical layout of the composite circuit, or None.

        Returns:
            PreparedBatch container with merged circuit, transpiled circuit, and bit mappings.
        """
        total_qubits = sum(job.require_circuit().num_qubits for job in jobs.values())
        total_clbits = sum(job.require_circuit().num_clbits for job in jobs.values())
        merged_circuit, classical_bits = self._compose_circuits(jobs, total_qubits, total_clbits)

        # Transpile composite circuit for target backend
        transpiled_circuit = build_pass_manager(
            machine, seed=seed, initial_layout=initial_layout
        ).run(merged_circuit)
        duration_per_shot = float(
            transpiled_circuit.estimate_duration(machine.quantum_machine.target, unit="s")
        )

        return PreparedBatch(
            job_ids=tuple(jobs),
            merged_circuit=merged_circuit,
            transpiled_circuit=transpiled_circuit,
            classical_bits=classical_bits,
            logical_qubits=total_qubits,
            duration_per_shot=duration_per_shot,
        )

    @staticmethod
    def _compose_circuits(
        jobs: dict[str, JobInfo],
        total_qubits: int,
        total_clbits: int,
    ) -> tuple[QuantumCircuit, dict[str, tuple[int, ...]]]:
        """Place jobs onto disjoint qubit and classical bit ranges."""
        merged_circuit = QuantumCircuit(
            QuantumRegister(total_qubits, "q"),
            ClassicalRegister(total_clbits, "meas"),
        )
        classical_bits = {}
        qubit_offset = clbit_offset = 0

        for job_id, job in jobs.items():
            circuit = job.require_circuit()
            bit_indices = tuple(range(clbit_offset, clbit_offset + circuit.num_clbits))
            merged_circuit.compose(
                circuit,
                qubits=range(qubit_offset, qubit_offset + circuit.num_qubits),
                clbits=bit_indices,
                inplace=True,
            )
            classical_bits[job_id] = bit_indices
            qubit_offset += circuit.num_qubits
            clbit_offset += circuit.num_clbits

        return merged_circuit, classical_bits

    # =========================================================================
    # Strategy 2: True Joint Execution (Subcircuits + Uncut Circuits)
    # =========================================================================

    @staticmethod
    def compose_joint_cutting_batch(
        jobs: dict[str, JobInfo],
    ) -> tuple[list[QuantumCircuit], dict[str, RegisterMeta]]:
        """Compose cut subcircuits and uncut circuits into a list of joint quantum circuits.

        Handles heterogeneous batches where some jobs are cut subexperiments (with QPD & obs registers)
        and other jobs are regular uncut circuits (meas registers).

        Joint circuit i runs subexperiment variant i of every cut subcircuit. Uncut circuits
        run once, in joint circuit 0 only: the batch's duration is the sum over joint
        circuits, so repeating them in every variant would charge an uncut job for runs
        whose results are never used.

        Args:
            jobs: Dictionary of jobs to run in this batch.

        Returns:
            Tuple of:
            - joint_circuits: List of composed QuantumCircuit objects ready for transpilation.
            - reg_meta: job name -> its registers, for result demultiplexing
              (SubcircuitRegisters or UncutRegisters).
        """
        variants = {k: v.subexperiments for k, v in jobs.items() if v.subexperiments is not None}
        uncut_jobs = {k: v for k, v in jobs.items() if v.subexperiments is None}

        # Subcircuits may have different numbers of variants; the longest sets the count
        # and shorter ones cycle through theirs
        max_sub_len = max((len(v) for v in variants.values()), default=1)

        joint_circuits: list[QuantumCircuit] = []
        reg_meta: dict[str, RegisterMeta] = {}
        for i in range(max_sub_len):
            joint_qc = QuantumCircuit()
            q_offset = 0
            for name, job_variants in variants.items():
                variant = job_variants[i % len(job_variants)]
                reg_meta[name] = _add_subcircuit(joint_qc, name, variant, q_offset, len(job_variants))
                q_offset += variant.num_qubits
            if i == 0:
                for name, job in uncut_jobs.items():
                    circuit = job.require_circuit()
                    reg_meta[name] = _add_uncut(joint_qc, name, circuit, q_offset)
                    q_offset += circuit.num_qubits
            joint_circuits.append(joint_qc)

        return joint_circuits, reg_meta


def _add_subcircuit(
    joint_qc: QuantumCircuit, name: str, variant: QuantumCircuit, q_offset: int, num_variants: int
) -> SubcircuitRegisters:
    """Append one subexperiment variant on fresh registers; return its register metadata.

    Its observable bits go to `obs_<name>` and its QPD bits (if any) to `qpd_<name>`.
    """
    joint_qc.add_register(QuantumRegister(variant.num_qubits, f"q_{name}"))

    obs_cr = next((cr for cr in variant.cregs if "obs" in cr.name), variant.cregs[0])
    qpd_cr = next(
        (cr for cr in variant.cregs if "qpd" in cr.name),
        variant.cregs[1] if len(variant.cregs) > 1 else None,
    )

    joint_obs = ClassicalRegister(obs_cr.size, f"obs_{name}")
    joint_qc.add_register(joint_obs)
    clbits_to_map = list(joint_obs)
    if qpd_cr:
        joint_qpd = ClassicalRegister(qpd_cr.size, f"qpd_{name}")
        joint_qc.add_register(joint_qpd)
        clbits_to_map += list(joint_qpd)

    qubits_to_map = list(range(q_offset, q_offset + variant.num_qubits))
    joint_qc.compose(variant, qubits=qubits_to_map, clbits=clbits_to_map, inplace=True)
    return SubcircuitRegisters(
        obs=f"obs_{name}", qpd=f"qpd_{name}" if qpd_cr else None, num_variants=num_variants
    )


def _add_uncut(joint_qc: QuantumCircuit, name: str, circuit: QuantumCircuit, q_offset: int) -> UncutRegisters:
    """Append an uncut circuit on fresh registers, measuring every qubit if it has no clbits."""
    joint_qc.add_register(QuantumRegister(circuit.num_qubits, f"q_{name}"))
    num_clbits = circuit.num_clbits if circuit.num_clbits > 0 else circuit.num_qubits
    meas_cr = ClassicalRegister(num_clbits, f"meas_{name}")
    joint_qc.add_register(meas_cr)

    qubits_to_map = list(range(q_offset, q_offset + circuit.num_qubits))
    if circuit.num_clbits > 0:
        joint_qc.compose(circuit, qubits=qubits_to_map, clbits=list(meas_cr), inplace=True)
    else:
        joint_qc.compose(circuit, qubits=qubits_to_map, inplace=True)
        joint_qc.measure(qubits_to_map, list(meas_cr))
    return UncutRegisters(meas=f"meas_{name}")
