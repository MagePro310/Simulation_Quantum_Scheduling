"""Pipeline for cutting quantum circuits and generating subcircuit jobs."""

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Qubit
from qiskit.primitives.containers import PrimitiveResult
from qiskit.quantum_info import PauliList
from qiskit_addon_cutting import (
    DeviceConstraints,
    OptimizationParameters,
    PartitionedCuttingProblem,
    expand_observables,
    find_cuts,
    generate_cutting_experiments,
    partition_problem,
)
from qiskit_addon_cutting.instructions import Move
from qiskit_addon_cutting.qpd import TwoQubitQPDGate, WeightType

from qsched.core.job import JobInfo
from qsched.log import get_logger
from qsched.pipeline.schedule.cutting.cut_placement import CutBudgetExceeded, CutPlan, plan_cut

logger = get_logger(__name__)


def _label_name(index: int) -> str:
    return chr(65 + index) if index < 26 else f"P{index}"


def cut_wires(circuit: QuantumCircuit) -> QuantumCircuit:
    """qiskit-addon-cutting's cut_wires, with the per-qubit cut count fixed.

    Same output as the library's (a CutWire becomes a Move QPD gate onto a fresh qubit
    placed right after the cut one; a qubit's wire segments are consecutive and the
    original Qubit object holds the last one, so expand_observables works unchanged).
    The library (0.10) counts cuts per qubit with itertools.groupby on an unsorted list,
    so cuts on one qubit that are not adjacent in the circuit are undercounted: too few
    qubits are allocated and the result is wrong or raises "Index out of range".
    """
    counts = Counter(
        circuit.find_bit(instruction.qubits[0]).index
        for instruction in circuit.data
        if instruction.operation.name == "cut_wire"
    )
    expanded = QuantumCircuit()
    mapping: list[int] = []
    for qubit in circuit.qubits:
        index = circuit.find_bit(qubit).index
        mapping.append(expanded.num_qubits)
        expanded.add_bits([Qubit() for _ in range(counts.get(index, 0))])
        expanded.add_bits([qubit])
    for qreg in circuit.qregs:
        expanded.add_register(qreg)
    expanded.add_bits(circuit.clbits)
    for creg in circuit.cregs:
        expanded.add_register(creg)
    for instruction in circuit.data:
        indices = [circuit.find_bit(q).index for q in instruction.qubits]
        if instruction.operation.name == "cut_wire":
            start = mapping[indices[0]]
            expanded.append(TwoQubitQPDGate.from_instruction(Move()), [expanded.qubits[start], expanded.qubits[start + 1]])
            mapping[indices[0]] += 1
        else:
            expanded.append(instruction.operation, [expanded.qubits[mapping[i]] for i in indices], instruction.clbits)
    return expanded


# Cut types (scheduling.cut_type). "gate": two-qubit gate cuts only, subcircuit sizes
# fixed by the caller (plan_cut). "wire": LO wire cuts only. "auto": qiskit-addon-cutting's
# cut finder over LO gate and wire cuts, or the exact gate cut if that is cheaper.
# Wire cuts are LO (no classical communication between subcircuits): the upstream piece
# measures the cut qubit, the downstream piece prepares a fresh one (the `Move` QPD,
# 8 terms, overhead 16 per wire).
CUT_TYPES = ("gate", "wire", "auto")
# Seed of find_cuts' search, so a cut is reproducible
FIND_CUTS_SEED = 0


@dataclass(frozen=True)
class FitPlan:
    """A cut whose subcircuits each fit `max_width` qubits, and what it costs.

    kind is "gate" (plan_cut on caller sizes) or "lo" (find_cuts, possibly with wire cuts).
    num_subexperiments is what every subcircuit runs: the product of the QPD terms of all
    cuts (6 per CNOT, 8 per wire), as generate_cutting_experiments produces them.
    A wire cut adds a qubit, so the widths of an "lo" plan can sum to more than the circuit's.
    """

    kind: str
    overhead: float
    num_subexperiments: int
    num_cuts: int
    num_wire_cuts: int
    widths: tuple[int, ...]
    gate_sizes: tuple[int, ...] | None = None
    cut_circuit: QuantumCircuit | None = field(default=None, compare=False, repr=False)


@dataclass
class CuttingContext:
    """Store metadata needed to reconstruct a cut circuit after execution."""

    parent_job: JobInfo
    clean_circuit: QuantumCircuit
    all_z_strings: list[str]
    subcircuits: dict[str, QuantumCircuit]
    subobservables: dict[str, PauliList]
    coefficients: list[tuple[float, WeightType]]
    partition_labels: list[str]
    overhead: float = 0.0
    sub_results: dict[str, PrimitiveResult] = field(default_factory=dict)  # label -> QPD result
    num_cuts: int = 0          # cut gates and wires (QPD bases)
    num_wire_cuts: int = 0
    reconstructed: bool = False  # the parent's result was built (ReconstructionHandler)

    @property
    def variance_factor(self) -> float:
        """Sum of the squared QPD coefficients (CutPlan.variance_factor)."""
        return math.fsum(weight * weight for weight, _ in self.coefficients)


class CircuitCutter:
    """Orchestrates circuit cutting into subcircuits into caller-specified partition sizes."""

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def cut_by_partition_sizes(
        self,
        parent_job: JobInfo,
        partition_sizes: list[int],
        max_subexperiments: int | None = None,
    ) -> dict[str, JobInfo]:
        """Cut a circuit into subcircuits of the given sizes, at the cheapest place.

        Which qubits fill each subcircuit is chosen by `plan_cut` to minimise the
        sampling overhead; subcircuit i (label 'A', 'B', ...) has partition_sizes[i] qubits.

        Args:
            parent_job: Original JobInfo requiring cutting.
            partition_sizes: List of qubit counts for each subcircuit (e.g. [5, 2] or [4, 3]).
            max_subexperiments: Budget on subexperiments per subcircuit; None means none.

        Returns:
            Dictionary mapping child job name to child JobInfo instance.

        Raises:
            CutBudgetExceeded: If the cheapest cut needs more subexperiments than the
                budget. Checked before any subexperiment is generated.
        """
        if parent_job.circuit is None:
            raise ValueError(f"Job {parent_job.job_name} has no circuit to cut.")

        clean_circuit = self._prepare_clean_circuit(parent_job.circuit)
        num_qubits = clean_circuit.num_qubits

        if sum(partition_sizes) != num_qubits:
            raise ValueError(
                f"Sum of partition sizes ({sum(partition_sizes)}) must match "
                f"circuit qubit count ({num_qubits})."
            )

        plan = plan_cut(clean_circuit, partition_sizes)
        if max_subexperiments is not None and plan.num_subexperiments > max_subexperiments:
            raise CutBudgetExceeded(
                f"cutting {parent_job.job_name} into {list(partition_sizes)} needs "
                f"{plan.num_subexperiments} subexperiments ({plan.num_cuts} cut gates) "
                f"> budget {max_subexperiments}"
            )
        partition_labels = [_label_name(part) for part in plan.labels]

        observables, all_z_strings = self._build_computational_observables(num_qubits)
        partitioned, subexperiments, coefficients = self._partition_and_generate_experiments(
            clean_circuit=clean_circuit,
            partition_labels=partition_labels,
            observables=observables,
        )

        overhead = self._calculate_overhead(partitioned)
        parent_job.cutting_overhead = overhead

        return self._build_child_jobs(
            parent_job=parent_job,
            clean_circuit=clean_circuit,
            partitioned=partitioned,
            subexperiments=subexperiments,
            coefficients=coefficients,
            partition_labels=partition_labels,
            overhead=overhead,
            all_z_strings=all_z_strings,
        )

    def plan_by_partition_sizes(
        self,
        parent_job: JobInfo,
        partition_sizes: list[int],
    ) -> CutPlan | None:
        """Cheapest cut for these sizes, without generating anything (None if impossible)."""
        if parent_job.circuit is None:
            return None
        clean_circuit = self._prepare_clean_circuit(parent_job.circuit)
        if sum(partition_sizes) != clean_circuit.num_qubits:
            return None
        return plan_cut(clean_circuit, partition_sizes)

    # -------------------------------------------------------------------------
    # Cuts that only need every subcircuit to fit a width (gate, wire or both)
    # -------------------------------------------------------------------------

    def plan_to_fit(
        self,
        parent_job: JobInfo,
        max_width: int,
        gate_sizes: list[int] | None,
        cut_type: str,
    ) -> FitPlan | None:
        """Cheapest cut into subcircuits of at most `max_width` qubits (None if none found).

        "gate" is the exact gate cut into `gate_sizes`; "wire" asks find_cuts for wire cuts
        only; "auto" takes the cheaper (fewest subexperiments, then lowest overhead) of the
        exact gate cut and find_cuts over gate and wire cuts. find_cuts' result is checked:
        a subcircuit wider than max_width or a library error discards it.
        """
        if cut_type not in CUT_TYPES:
            raise ValueError(f"cut_type must be one of {CUT_TYPES}, got {cut_type!r}.")
        if parent_job.circuit is None:
            return None
        clean_circuit = self._prepare_clean_circuit(parent_job.circuit)
        candidates: list[FitPlan] = []
        if cut_type in ("gate", "auto") and gate_sizes and sum(gate_sizes) == clean_circuit.num_qubits:
            plan = plan_cut(clean_circuit, list(gate_sizes))
            candidates.append(FitPlan(
                kind="gate", overhead=plan.overhead, num_subexperiments=plan.num_subexperiments,
                num_cuts=plan.num_cuts, num_wire_cuts=0, widths=tuple(gate_sizes), gate_sizes=tuple(gate_sizes),
            ))
        if cut_type in ("wire", "auto"):
            lo_plan = self._lo_plan(clean_circuit, max_width, gate_lo=cut_type == "auto")
            if lo_plan is not None:
                candidates.append(lo_plan)
        if not candidates:
            return None
        return min(candidates, key=lambda p: (p.num_subexperiments, p.overhead, p.kind != "gate"))

    def cut_to_fit(
        self,
        parent_job: JobInfo,
        max_width: int,
        gate_sizes: list[int] | None,
        cut_type: str,
        max_subexperiments: int | None = None,
    ) -> dict[str, JobInfo]:
        """Cut a circuit so every subcircuit fits `max_width` qubits (see plan_to_fit).

        Raises:
            CutBudgetExceeded: If no such cut exists or it needs more subexperiments than
                the budget. Checked before any subexperiment is generated.
        """
        plan = self.plan_to_fit(parent_job, max_width, gate_sizes, cut_type)
        if plan is None:
            raise CutBudgetExceeded(
                f"no {cut_type} cut of {parent_job.job_name} into subcircuits of <= {max_width} qubits"
            )
        if max_subexperiments is not None and plan.num_subexperiments > max_subexperiments:
            raise CutBudgetExceeded(
                f"cutting {parent_job.job_name} into subcircuits of <= {max_width} qubits ({cut_type}) needs "
                f"{plan.num_subexperiments} subexperiments ({plan.num_cuts} cuts, {plan.num_wire_cuts} of them "
                f"wire cuts) > budget {max_subexperiments}"
            )
        if plan.kind == "gate":
            assert plan.gate_sizes is not None  # every gate plan records its sizes
            return self.cut_by_partition_sizes(parent_job, list(plan.gate_sizes), max_subexperiments)
        return self._cut_marked_circuit(parent_job, plan.cut_circuit, plan.num_wire_cuts)

    def cut_marked_wires(
        self,
        parent_job: JobInfo,
        marked_circuit: QuantumCircuit,
        partition_labels: list | None = None,
        max_subexperiments: int | None = None,
    ) -> dict[str, JobInfo]:
        """Cut at the `CutWire` markers a caller placed in the parent's clean circuit (LO wire cuts).

        marked_circuit is the parent circuit without final measurements, with CutWire
        instructions inserted. partition_labels gives, for every qubit of
        cut_wires(marked_circuit), its subcircuit; None groups qubits by connectivity.

        Raises:
            CutBudgetExceeded: If the cut needs more subexperiments than the budget (8 per wire).
        """
        wires = sum(1 for inst in marked_circuit.data if inst.operation.name == "cut_wire")
        terms = 8 ** wires
        if max_subexperiments is not None and terms > max_subexperiments:
            raise CutBudgetExceeded(
                f"cutting {parent_job.job_name} at {wires} wires needs {terms} subexperiments "
                f"> budget {max_subexperiments}"
            )
        return self._cut_marked_circuit(parent_job, marked_circuit, wires, partition_labels)

    def _lo_plan(self, clean_circuit: QuantumCircuit, max_width: int, gate_lo: bool) -> FitPlan | None:
        """find_cuts' cut (LO wire cuts, and gate cuts if gate_lo), or None if unusable."""
        try:
            cut_circuit, _metadata = find_cuts(
                clean_circuit,
                OptimizationParameters(seed=FIND_CUTS_SEED, gate_lo=gate_lo, wire_lo=True),
                DeviceConstraints(qubits_per_subcircuit=max_width),
            )
            partitioned = partition_problem(cut_wires(cut_circuit))
        except Exception as err:  # the library's search or transforms can fail on some circuits
            logger.debug("find_cuts gave no usable LO cut (%s: %s); falling back.", type(err).__name__, err)
            return None
        widths = tuple(sub.num_qubits for sub in partitioned.subcircuits.values())
        if len(widths) < 2 or max(widths) > max_width:
            return None
        bases = list(partitioned.bases)
        return FitPlan(
            kind="lo",
            overhead=float(math.prod(b.overhead for b in bases)),
            num_subexperiments=int(math.prod(len(b.maps) for b in bases)),
            num_cuts=len(bases),
            num_wire_cuts=sum(1 for inst in cut_circuit.data if inst.operation.name == "cut_wire"),
            widths=widths,
            cut_circuit=cut_circuit,
        )

    def _cut_marked_circuit(
        self,
        parent_job: JobInfo,
        cut_circuit: QuantumCircuit,
        num_wire_cuts: int,
        partition_labels: list | None = None,
    ) -> dict[str, JobInfo]:
        """Generate the subcircuits of a circuit carrying cut markers (CutWire, TwoQubitQPDGate),
        observables expanded to the new wires."""
        clean_circuit = self._prepare_clean_circuit(parent_job.circuit)
        observables, all_z_strings = self._build_computational_observables(clean_circuit.num_qubits)
        expanded = cut_wires(cut_circuit)
        partitioned = partition_problem(
            expanded,
            partition_labels=partition_labels,
            observables=expand_observables(observables, clean_circuit, expanded),
        )
        # Library labels are integers; children are named A, B, ... like gate cuts
        letters = {label: _label_name(index) for index, label in enumerate(partitioned.subcircuits)}
        relabelled = partitioned._replace(
            subcircuits={letters[k]: v for k, v in partitioned.subcircuits.items()},
            subobservables={letters[k]: v for k, v in partitioned.subobservables.items()},
        )
        subexperiments, coefficients = generate_cutting_experiments(
            relabelled.subcircuits, relabelled.subobservables, num_samples=np.inf,
        )
        overhead = self._calculate_overhead(relabelled)
        parent_job.cutting_overhead = overhead
        children = self._build_child_jobs(
            parent_job=parent_job,
            clean_circuit=clean_circuit,
            partitioned=relabelled,
            subexperiments=subexperiments,
            coefficients=coefficients,
            partition_labels=list(relabelled.subcircuits),
            overhead=overhead,
            all_z_strings=all_z_strings,
        )
        context = parent_job.cutting_context
        assert context is not None  # set when the children were built
        context.num_wire_cuts = num_wire_cuts
        return children

    # -------------------------------------------------------------------------
    # Dedicated Sub-functions (Single Responsibility)
    # -------------------------------------------------------------------------

    def _prepare_clean_circuit(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Prepare circuit without classical measurement bits for qiskit-addon-cutting."""
        if circuit.num_clbits > 0:
            return circuit.remove_final_measurements(inplace=False)
        return circuit.copy()

    def _build_computational_observables(self, num_qubits: int) -> tuple[PauliList, list[str]]:
        """Generate all 2^n Pauli Z/I strings and PauliList for full distribution reconstruction.

        Note on Computational Observables & Fidelity:
            Full quasi-probability distribution reconstruction and Hellinger fidelity computation
            require the complete computational Z-basis expectations (all 2^n Pauli strings) to perform
            the inverse Walsh-Hadamard transform. For cost estimation without reconstruction, use
            `plan_by_partition_sizes`, which skips observable generation entirely.
        """
        all_z_strings = ["".join(s) for s in itertools.product(["I", "Z"], repeat=num_qubits)]
        return PauliList(all_z_strings), all_z_strings

    def _partition_and_generate_experiments(
        self,
        clean_circuit: QuantumCircuit,
        partition_labels: list[str],
        observables: PauliList,
    ) -> tuple[PartitionedCuttingProblem, dict[str, list[QuantumCircuit]], list[tuple[float, WeightType]]]:
        """Partition circuit graph and generate cutting subexperiments."""
        partitioned = partition_problem(
            clean_circuit,
            partition_labels=partition_labels,
            observables=observables,
        )
        subexperiments, coefficients = generate_cutting_experiments(
            partitioned.subcircuits,
            partitioned.subobservables,
            num_samples=np.inf,
        )
        return partitioned, subexperiments, coefficients

    def _calculate_overhead(self, partitioned: PartitionedCuttingProblem) -> float:
        """Calculate QPD sampling overhead from cut bases."""
        if partitioned.bases:
            return float(math.prod(b.overhead for b in partitioned.bases))
        return 0.0

    def _build_child_jobs(
        self,
        parent_job: JobInfo,
        clean_circuit: QuantumCircuit,
        partitioned: PartitionedCuttingProblem,
        subexperiments: dict[str, list[QuantumCircuit]],
        coefficients: list[tuple[float, WeightType]],
        partition_labels: list[str],
        overhead: float,
        all_z_strings: list[str],
    ) -> dict[str, JobInfo]:
        """Instantiate child JobInfo objects and link them with CuttingContext."""
        context = CuttingContext(
            parent_job=parent_job,
            clean_circuit=clean_circuit,
            all_z_strings=all_z_strings,
            subcircuits=partitioned.subcircuits,
            subobservables=partitioned.subobservables,
            coefficients=coefficients,
            partition_labels=partition_labels,
            overhead=overhead,
            num_cuts=len(partitioned.bases),
        )
        parent_job.cutting_context = context

        children_jobs: dict[str, JobInfo] = {}
        for label, sub_circuit in partitioned.subcircuits.items():
            child_name = f"{parent_job.job_name}_sub_{label}"
            child_job = JobInfo(
                job_name=child_name,
                circuit=sub_circuit,
                num_qubits=sub_circuit.num_qubits,
                shots=parent_job.shots,
                arrival_time=parent_job.arrival_time,
                priority=parent_job.priority,
                parent_job=parent_job,
                partition_label=label,
                subexperiments=subexperiments[label],
                cutting_overhead=overhead,
            )
            children_jobs[child_name] = child_job

        parent_job.children_jobs = children_jobs
        return children_jobs
