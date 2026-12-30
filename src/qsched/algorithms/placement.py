"""Where on a device a job's qubits go, for the algorithms whose papers place them.

A shared device makes the qubits part of the schedule: two jobs need disjoint regions, and
which qubits a job gets decides how many SWAPs and how much noise it meets. Algorithms that
decide this set `SchedulerJobInfo.initial_layout`; the engine compiles the batch with it. All
others leave it None and Qiskit places the batch.

Two ways to place one job, both scored by the estimate the other algorithms use (the product
of (1 - calibrated error) over the job compiled as the engine compiles it, readout included):

- `best_placement`: mapomatic's (github.com/Qiskit-Partners/mapomatic), used by NoTaDS and
  QOS. The job is compiled once, every embedding of the compiled circuit's two-qubit gates in
  the coupling graph is scored, and the best one gives the starting qubits.
- `region_placements`: one placement per connected set of as many qubits as the job has,
  best first, used where jobs share the device (ResourceAware, QOS). Within a set the
  compiler chooses, on the device cut down to the set.

MTMB ranks the regions by a score of its own and takes `region_layout` in the one it chooses.
QuCloud+ has its own way (`baselines/qucloud_mapping.py`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from itertools import islice

import rustworkx as rx
from qiskit import QuantumCircuit
from qiskit.transpiler import Target, generate_preset_pass_manager

from qsched.algorithms.estimators import (
    ESTIMATE_SEED,
    compile_alone,
    is_calibrated,
    representative_circuit,
    success_probability,
)
from qsched.core.job import JobInfo
from qsched.core.machine import MachineCharacteristic

# Embeddings scored per job and device. Only circuits with several qubits in no two-qubit gate
# have more (each such qubit can go anywhere); then the best of the first ones is taken.
MAX_EMBEDDINGS = 20_000

_NON_OPERATIONS = ("barrier", "delay")


@dataclass(frozen=True)
class Placement:
    """One job's qubits on one device."""

    layout: tuple[int, ...]    # physical qubit where each circuit qubit starts
    qubits: frozenset[int]     # every physical qubit the compiled job uses, routing included
    fidelity: float            # estimated success probability of the job compiled with this layout
    compiled: QuantumCircuit = field(compare=False, repr=False)   # the job alone, compiled with it


class Device:
    """A calibrated machine's coupling graph and gate errors."""

    def __init__(self, machine: MachineCharacteristic) -> None:
        self.machine = machine
        self.target: Target = machine.quantum_machine.target
        self.graph: rx.PyGraph = rx.PyGraph(multigraph=False)
        self.graph.add_nodes_from(range(self.target.num_qubits))
        for a, b in self.target.build_coupling_map().get_edges():
            self.graph.add_edge(a, b, None)
        self._regions: dict[int, list[frozenset[int]]] = {}

    @classmethod
    def of(cls, machines: dict[str, MachineCharacteristic]) -> dict[str, Device]:
        """A Device for each calibrated machine (the others have no qubits to choose from)."""
        return {name: cls(machine) for name, machine in machines.items() if is_calibrated(machine)}

    @cached_property
    def distances(self) -> list[list[int]]:
        """Edges on the shortest path between every two qubits (the device is connected)."""
        return [[int(d) for d in row] for row in rx.distance_matrix(self.graph)]

    def neighbours(self, qubits: Iterable[int]) -> set[int]:
        """Qubits coupled to one of `qubits`, themselves left out."""
        inside = set(qubits)
        return {n for q in inside for n in self.graph.neighbors(q)} - inside

    def error(self, gate: str, qubits: tuple[int, ...]) -> float:
        """Calibrated error of a gate on these qubits, in either direction (0 if not calibrated)."""
        calibrated = (self.target[gate] if gate in self.target.operation_names else None) or {}
        properties = calibrated.get(qubits) or calibrated.get(qubits[::-1])
        return (properties.error or 0.0) if properties is not None else 0.0

    @cached_property
    def link_errors(self) -> dict[tuple[int, int], float]:
        """Error of the best two-qubit gate on each coupled pair, lower qubit first."""
        errors: dict[tuple[int, int], float] = {}
        for name in self.target.operation_names:
            for where in self.target[name] or ():
                if where is not None and len(where) == 2:
                    pair = (min(where), max(where))
                    errors[pair] = min(errors.get(pair, 1.0), self.error(name, where))
        return errors

    def link_error(self, a: int, b: int) -> float:
        """Error of the best two-qubit gate between two coupled qubits."""
        return self.link_errors[min(a, b), max(a, b)]

    def readout_error(self, qubit: int) -> float:
        """Calibrated measurement error of a qubit."""
        return self.error("measure", (qubit,))

    def regions(self, width: int) -> list[frozenset[int]]:
        """Every connected set of `width` qubits, in a fixed order."""
        if width not in self._regions:
            found = {frozenset([q]) for q in self.graph.node_indices()}
            for _ in range(width - 1):
                found = {region | {q} for region in found for q in self.neighbours(region)}
            self._regions[width] = sorted(found, key=sorted)
        return self._regions[width]

    def largest_region_without(self, taken: Iterable[int]) -> int:
        """Size of the largest connected set of qubits outside `taken`."""
        left = sorted(set(self.graph.node_indices()) - set(taken))
        return max(map(len, rx.connected_components(self.graph.subgraph(left))), default=0)

    def separation(self, first: Iterable[int], second: Iterable[int]) -> int:
        """Qubits on the shortest path between two sets, ends left out (0: coupled, -1: they overlap)."""
        others = set(second)
        return min(self.distances[a][b] for a in first for b in others) - 1


def best_placement(info: JobInfo, device: Device) -> Placement:
    """mapomatic's placement: the least noisy embedding of the job, as compiled, in the device."""
    compiled = compile_alone(info, device.machine)
    gates = _gates(compiled)
    position = {q: i for i, q in enumerate(sorted(_touched(compiled)))}

    best: dict[int, int] = {}
    best_success = -1.0
    for embedding in _embeddings(gates, position, device):
        success = 1.0
        for (name, qubits), count in gates.items():
            success *= (1.0 - device.error(name, tuple(embedding[position[q]] for q in qubits))) ** count
        if success > best_success:
            best, best_success = embedding, success
    return placed(info, device, tuple(best[position[q]] for q in _start(compiled)))


def region_placements(info: JobInfo, device: Device) -> list[Placement]:
    """A placement on each connected region of the job's width, highest estimated fidelity first."""
    regions = device.regions(representative_circuit(info).num_qubits)
    placements = [placed(info, device, region_layout(info, region, device)) for region in regions]
    return sorted(placements, key=lambda p: -p.fidelity)   # stable: ties keep the regions' order


def region_layout(info: JobInfo, region: Iterable[int], device: Device) -> tuple[int, ...]:
    """The compiler's layout of a job on the device cut down to `region`, a connected set of its width."""
    qubits = sorted(region)
    compiled = generate_preset_pass_manager(
        optimization_level=device.machine.optimization_level,
        target=_cut_down(device.target, qubits),
        seed_transpiler=ESTIMATE_SEED,
    ).run(representative_circuit(info))
    return tuple(qubits[i] for i in _start(compiled))


def placed(info: JobInfo, device: Device, layout: tuple[int, ...]) -> Placement:
    """The placement a layout gives, estimated on the job compiled with it on the whole device."""
    compiled = compile_alone(info, device.machine, layout)
    return Placement(layout, frozenset(_touched(compiled)), success_probability(compiled, device.target), compiled)


def _gates(compiled: QuantumCircuit) -> Counter[tuple[str, tuple[int, ...]]]:
    """How often each operation runs on each physical qubit (pair)."""
    return Counter(
        (i.operation.name, tuple(compiled.find_bit(q).index for q in i.qubits))
        for i in compiled.data if i.operation.name not in _NON_OPERATIONS
    )


def _start(compiled: QuantumCircuit) -> list[int]:
    """Physical qubit where each circuit qubit starts (a one-qubit device has no layout to choose)."""
    if compiled.layout is None:
        return list(range(compiled.num_qubits))
    return list(compiled.layout.initial_index_layout(filter_ancillas=True))


def _touched(compiled: QuantumCircuit) -> set[int]:
    """Physical qubits the compiled circuit starts on or runs an operation on."""
    return {q for _, qubits in _gates(compiled) for q in qubits} | set(_start(compiled))


def _embeddings(
    gates: Counter[tuple[str, tuple[int, ...]]], position: dict[int, int], device: Device
) -> Iterator[dict[int, int]]:
    """Maps position -> physical qubit that keep every two-qubit gate on coupled qubits."""
    pattern: rx.PyGraph = rx.PyGraph(multigraph=False)
    pattern.add_nodes_from(range(len(position)))
    for _, qubits in gates:
        if len(qubits) == 2:
            pattern.add_edge(position[qubits[0]], position[qubits[1]], None)
    for mapping in islice(rx.vf2_mapping(device.graph, pattern, subgraph=True, induced=False), MAX_EMBEDDINGS):
        yield {inside: physical for physical, inside in mapping.items()}


def _cut_down(target: Target, qubits: list[int]) -> Target:
    """The device with only these qubits, renumbered from 0 in the order given."""
    index = {q: i for i, q in enumerate(qubits)}
    properties = target.qubit_properties
    small = Target(
        num_qubits=len(qubits),
        dt=target.dt,
        granularity=target.granularity,
        min_length=target.min_length,
        pulse_alignment=target.pulse_alignment,
        acquire_alignment=target.acquire_alignment,
        qubit_properties=[properties[q] for q in qubits] if properties else None,
    )
    for name in target.operation_names:
        calibrated = target[name]
        operation = target.operation_from_name(name)
        if calibrated is None or None in calibrated:   # runs anywhere, like if_else
            small.add_instruction(operation, name=name)
            continue
        kept = {tuple(index[q] for q in where): what for where, what in calibrated.items()
                if all(q in index for q in where)}
        if kept:
            small.add_instruction(operation, kept, name=name)
    return small
