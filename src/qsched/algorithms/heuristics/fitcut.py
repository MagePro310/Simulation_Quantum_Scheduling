"""FitCut: community-based wire cutting and Weighted Closest-First scheduling.

After Kan, Du, Palma, Stein, Liu, Wei, Chen, Li & Mao, "Scalable Circuit Cutting and
Scheduling in a Resource-constrained and Distributed Quantum System" (IEEE QCE 2024,
arXiv:2405.04514; no code published). Three steps:

1. Graph (Sec. IV-A). Nodes are the circuit's two-qubit gates, one-qubit gates dropped;
   an edge joins two gates that share a wire, weighted by the number of shared wires
   (at most 2), so degree <= 4. A set C of gates then spans q_C = 2|C| - sum of its
   internal edge weights wire segments (Eq. 3): the qubits its subcircuit needs.
2. Cut (Sec. IV-B/C, Alg. 3). Louvain-style modularity communities (Eq. 1-2, after
   Blondel et al.) under the constraint q_C <= max worker capacity / 2 (Eq. 4); then,
   bottom-up, each community (super vertex) moves to a neighbouring partition when that
   lowers Obj_nc = sum_P q_P - q_input (Eq. 5, one extra qubit per wire cut), ties broken
   by Obj_ru = idle qubits of the Weighted Closest-First assignment (Eq. 6, Alg. 2), while
   every partition fits the largest worker. Edges between partitions are wire cuts.
3. Schedule (Alg. 1, Weighted Closest-First). Each piece goes to the smallest worker it
   fits (FC); then, from the largest worker down, a worker holding more than
   Max = ceil(mean count over the workers at least as large) pieces hands pieces to those
   larger-or-equal workers holding fewer than Min = Max - 1, then fewer than Max (MO).

Choices where the paper leaves a value open or assumes a setting this benchmark lacks:
- Batch: the paper's input is one large circuit. Here Alg. 1 places the pieces and the uncut
  jobs of the whole batch, this repository's extension; if every job fits a machine there is
  nothing to cut and only Alg. 1 is left.
- Which circuits are cut. The paper cuts circuits larger than its workers. Here those
  arrive already cut by PreSchedule (gate cuts, the same input every algorithm gets);
  FitCut re-cuts each such parent with its own wire cuts and replaces those pieces.
  Circuits that fit a machine run whole. If FitCut's cut is infeasible or exceeds
  `scheduling.max_subexperiments` (8 per wire: at most 2 wires at the default 216), the
  PreSchedule pieces are kept (`kept_gate_cut`).
- Execution: qiskit-addon-cutting's LO wire cut (CutWire -> Move QPD), the same
  measure-and-prepare wire cut as the paper's reconstruction reference (Peng et al.).
- Feasibility: Alg. 3 line 12 writes max(QC_P) < max(QC_W), Sec. IV-C QC_P <= max(QC_W);
  the latter is used, so a piece may fill the largest worker.
- Alg. 3 resets the best objective to infinity per vertex, which would accept any move;
  a move is accepted only if it improves on the current partition (lexicographic
  (Obj_nc, Obj_ru)), so the loop terminates.
- Louvain's random vertex order is seeded (`seed`, default 0); modularity resolution 1.
- A wire is cut right before the two-qubit gate of the next partition; one-qubit gates in
  between stay with the earlier one. Qubits without two-qubit gates join the partition
  with the most spare qubits.
- Workers: each machine is one worker, its capacity its qubits. Pieces on a worker run
  one at a time in input order (the paper gives each worker a list of subcircuits and
  measures accumulated depth; it states no multi-programming or order).

Notation in the code:
    gate graph       `gate_graph(circuit)` -> (two-qubit gates, `adjacency[a][b]` = shared wires)
    q_C              `segments(members, adjacency)` (Eq. 3)
    communities      `constrained_communities` (Louvain levels: `_louvain_level`), with
                     `max_qubits` = largest capacity / 2 (Eq. 4)
    Obj_nc, Obj_ru   the pair `objective(labels)` returns in `merge_partitions` (Alg. 3);
                     Obj_ru alone: `idle_qubits`
    Alg. 1 (WCF)     `weighted_closest_first`; Max and Min: `most`, `least`
    wire cuts        `mark_wire_cuts`, then `cutter_pipeline.cut_wires`; `expanded_labels`
                     maps each partition to the qubits of the cut circuit
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from qiskit import QuantumCircuit
from qiskit_addon_cutting.instructions import CutWire

from qsched.algorithms.common import arrival_order, queue_one_at_a_time
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting.cut_placement import CutBudgetExceeded
from qsched.pipeline.schedule.cutting.cutter_pipeline import cut_wires
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper
from qsched.utils.circuits import NON_GATES

# adjacency[a][b]: wires gates a and b share (gate_graph)
Adjacency = dict[int, dict[int, int]]


# ----------------------------------------------------------------------------- graph

def gate_graph(circuit: QuantumCircuit) -> tuple[list[tuple[int, int]], dict[int, dict[int, int]]]:
    """Two-qubit gates (as qubit pairs, in circuit order) and the weighted gate adjacency.

    Gates i and j are adjacent if j directly follows i on a wire (no two-qubit gate in
    between); the weight counts such wires (1 or 2).
    """
    gates: list[tuple[int, int]] = []
    adjacency: dict[int, dict[int, int]] = defaultdict(dict)
    last_on_wire: dict[int, int] = {}
    for instruction in circuit.data:
        if instruction.operation.name in NON_GATES or len(instruction.qubits) != 2:
            continue
        first, second = (circuit.find_bit(q).index for q in instruction.qubits)
        qubits = (first, second)
        index = len(gates)
        gates.append(qubits)
        adjacency[index]
        for qubit in qubits:
            previous = last_on_wire.get(qubit)
            if previous is not None:
                adjacency[index][previous] = adjacency[index].get(previous, 0) + 1
                adjacency[previous][index] = adjacency[previous].get(index, 0) + 1
            last_on_wire[qubit] = index
    return gates, dict(adjacency)


def segments(members: Iterable[int], adjacency: Adjacency) -> int:
    """q_C = 2|C| - internal edge weight (Eq. 3): the wire segments the gates span."""
    gates = set(members)
    internal = sum(w for u in gates for v, w in adjacency[u].items() if v in gates and u < v)
    return 2 * len(gates) - internal


# --------------------------------------------------------------------- communities

def constrained_communities(adjacency: Adjacency, max_qubits: int, seed: int = 0) -> list[set[int]]:
    """Louvain modularity communities whose q_C stays <= max_qubits (Eq. 1-4)."""
    nodes = sorted(adjacency)
    if not nodes:
        return []
    degree = {u: sum(adjacency[u].values()) for u in nodes}
    m = sum(degree.values()) / 2
    units: list[set[int]] = [{u} for u in nodes]
    if m == 0:
        return units
    rng = random.Random(seed)
    while True:
        moved_any, units = _louvain_level(units, adjacency, degree, m, max_qubits, rng)
        if not moved_any:
            return units


def _louvain_level(
    units: list[set[int]],
    adjacency: Adjacency,
    degree: dict[int, int],
    m: float,
    max_qubits: int,
    rng: random.Random,
) -> tuple[bool, list[set[int]]]:
    """One level: local moving of units between communities, then the communities."""
    unit_degree = [sum(degree[u] for u in unit) for unit in units]
    unit_links = _unit_links(units, adjacency)
    community = list(range(len(units)))
    members: dict[int, set[int]] = {i: {i} for i in range(len(units))}
    total = {i: unit_degree[i] for i in range(len(units))}

    def qubits(unit_ids: set[int]) -> int:
        return segments(set[int]().union(*(units[i] for i in unit_ids)), adjacency)

    moved_any = False
    improved = True
    while improved:
        improved = False
        order = list(range(len(units)))
        rng.shuffle(order)
        for i in order:
            old = community[i]
            members[old].discard(i)
            total[old] -= unit_degree[i]

            def fits(c: int, unit: int = i) -> bool:
                return qubits(members[c] | {unit}) <= max_qubits

            best = _best_community(i, old, community, unit_links[i], total, unit_degree, m, fits=fits)
            members[best].add(i)
            total[best] += unit_degree[i]
            community[i] = best
            if best != old:
                improved = moved_any = True
    merged = [set[int]().union(*(units[i] for i in ids)) for ids in members.values() if ids]
    return moved_any, merged


def _unit_links(units: list[set[int]], adjacency: Adjacency) -> list[dict[int, int]]:
    """For each unit, the edge weight it shares with every other unit."""
    owner = {u: i for i, unit in enumerate(units) for u in unit}
    unit_links: list[dict[int, int]] = []
    for unit in units:
        links: dict[int, int] = defaultdict(int)
        for u in unit:
            for v, w in adjacency[u].items():
                if owner[v] != owner[u]:
                    links[owner[v]] += w
        unit_links.append(links)
    return unit_links


def _best_community(
    i: int,
    old: int,
    community: list[int],
    links: dict[int, int],
    total: dict[int, int],
    unit_degree: list[int],
    m: float,
    fits: Callable[[int], bool],
) -> int:
    """The neighbouring community whose modularity gain for unit i is highest and that
    still `fits` (Eq. 4); its own community `old` unless another gains strictly more."""
    weights: dict[int, int] = defaultdict(int)
    for j, w in links.items():
        weights[community[j]] += w

    def gain(c: int) -> float:
        return weights.get(c, 0) / m - total[c] * unit_degree[i] / (2 * m * m)

    best, best_gain = old, gain(old)
    for c in sorted(weights):
        if c == old:
            continue
        g = gain(c)
        if g > best_gain + 1e-12 and fits(c):
            best, best_gain = c, g
    return best


# ------------------------------------------------------------ Weighted Closest-First

def weighted_closest_first(widths: dict[Any, int], capacities: dict[str, int]) -> dict[str, list[Any]]:
    """Alg. 1: pieces (name -> qubits) to workers (name -> capacity), FC then MO balancing."""
    order = list(capacities)
    assignment: dict[str, list[Any]] = {w: [] for w in order}
    for piece, width in widths.items():
        fitting = [w for w in order if capacities[w] >= width]
        if not fitting:
            raise ValueError(f"FitCut: piece {piece!r} ({width} qubits) fits no worker.")
        closest = min(fitting, key=lambda w: (capacities[w], order.index(w)))
        assignment[closest].append(piece)
    for worker in sorted(order, key=lambda w: (-capacities[w], order.index(w))):
        larger = [w for w in order if capacities[w] >= capacities[worker]]
        most = math.ceil(sum(len(assignment[w]) for w in larger) / len(larger))
        least = most - 1
        for target in sorted(larger, key=lambda w: (capacities[w], order.index(w))):
            if target == worker:
                continue
            while len(assignment[worker]) > most and len(assignment[target]) < least:
                assignment[target].append(assignment[worker].pop())
            while len(assignment[worker]) > most and len(assignment[target]) < most:
                assignment[target].append(assignment[worker].pop())
    return assignment


def idle_qubits(assignment: dict[str, list[Any]], widths: dict[Any, int], capacities: dict[str, int]) -> int:
    """Obj_ru (Eq. 6): sum over workers and their pieces of the qubits left unused."""
    return sum(capacities[w] - widths[p] for w, pieces in assignment.items() for p in pieces)


# -------------------------------------------------------------- bottom-up merging

def merge_partitions(
    communities: list[set[int]], adjacency: Adjacency, num_qubits: int, capacities: dict[str, int]) -> list[set[int]]:
    """Alg. 3: move communities between neighbouring partitions while (Obj_nc, Obj_ru) drops."""
    limit = max(capacities.values())
    owner = {u: c for c, members in enumerate(communities) for u in members}
    neighbours = [
        {owner[v] for u in members for v in adjacency[u] if owner[v] != c}
        for c, members in enumerate(communities)
    ]
    partition = list(range(len(communities)))     # community -> partition id

    def groups(labels: list[int]) -> dict[int, set[int]]:
        found: dict[int, set[int]] = defaultdict(set)
        for c, p in enumerate(labels):
            found[p] |= communities[c]
        return found

    def objective(labels: list[int]) -> tuple[int, int] | None:
        widths = {p: segments(g, adjacency) for p, g in groups(labels).items()}
        if max(widths.values()) > limit:
            return None
        assignment = weighted_closest_first(widths, capacities)
        return sum(widths.values()) - num_qubits, idle_qubits(assignment, widths, capacities)

    current = objective(partition)
    improved = True
    while improved:
        improved = False
        for c in range(len(communities)):
            best, best_target = current, None
            for target in sorted({partition[n] for n in neighbours[c]} - {partition[c]}):
                trial = list(partition)
                trial[c] = target
                value = objective(trial)
                if value is not None and (best is None or value < best):
                    best, best_target = value, target
            if best_target is not None:
                partition[c] = best_target
                current = best
                improved = True
    return list(groups(partition).values())


# ------------------------------------------------------------------- wire placement

def mark_wire_cuts(circuit: QuantumCircuit, gate_partition: list[int]) -> tuple[QuantumCircuit, list[list[int | None]]]:
    """The circuit with a CutWire before every two-qubit gate whose wire comes from another
    partition, and for each qubit the partition of each of its wire segments (None for a
    qubit without two-qubit gates)."""
    marked = QuantumCircuit(*circuit.qregs, *circuit.cregs)
    segment_parts: list[list[int | None]] = [[None] for _ in range(circuit.num_qubits)]
    index = 0
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name not in NON_GATES and len(instruction.qubits) == 2:
            part = gate_partition[index]
            index += 1
            for qubit in instruction.qubits:
                parts = segment_parts[circuit.find_bit(qubit).index]
                if parts[-1] is None:
                    parts[-1] = part
                elif parts[-1] != part:
                    marked.append(CutWire(), [qubit])
                    parts.append(part)
        marked.append(operation, instruction.qubits, instruction.clbits)
    return marked, segment_parts


def expanded_labels(
    marked: QuantumCircuit, segment_parts: list[list[int | None]], max_width: int
) -> list[int] | None:
    """Subcircuit of every qubit of cut_wires(marked), or None if inconsistent or too wide.

    cut_wires puts a qubit's wire segments next to each other, in order, so qubit q's
    segment s is expanded qubit sum(segments of qubits < q) + s. Every two-qubit gate of
    the expanded circuit (QPD gates aside) must join qubits of one subcircuit.
    """
    expanded = cut_wires(marked)
    partial: list[int | None] = [part for parts in segment_parts for part in parts]
    if len(partial) != expanded.num_qubits:
        return None
    width: dict[int, int] = defaultdict(int)
    for label in partial:
        if label is not None:
            width[label] += 1
    labels = _label_idle_qubits(partial, width)
    if labels is None:
        return None
    if not _gates_within_subcircuits(expanded, labels):
        return None
    if max(width.values()) > max_width:
        return None
    return labels


def _label_idle_qubits(labels: list[int | None], width: dict[int, int]) -> list[int] | None:
    """The labels with each qubit without a two-qubit gate (label None) given the partition
    with the fewest qubits so far (the lowest label on ties); None if there is no partition."""
    resolved: list[int] = []
    for label in labels:
        if label is not None:
            resolved.append(label)
            continue
        if not width:
            return None
        smallest = min(width, key=lambda p: (width[p], p))
        width[smallest] += 1
        resolved.append(smallest)
    return resolved


def _gates_within_subcircuits(expanded: QuantumCircuit, labels: list[int]) -> bool:
    """Whether every two-qubit gate (QPD gates aside) joins qubits of one subcircuit."""
    for instruction in expanded.data:
        name = instruction.operation.name
        if name.startswith("qpd") or name in NON_GATES or len(instruction.qubits) < 2:
            continue
        if len({labels[expanded.find_bit(q).index] for q in instruction.qubits}) != 1:
            return False
    return True


# ----------------------------------------------------------------------- algorithm

@register_algorithm("FitCut")
class FitCut:
    """Community-based wire cutting of oversized circuits, then Weighted Closest-First."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.cuts: dict[str, dict[str, Any]] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Re-cut oversized jobs with FitCut's wire cuts, then place pieces by Weighted Closest-First."""
        capacities = {name: int(machine.capacity) for name, machine in machines.items()}
        self.cuts = {}
        jobs = self._recut_oversized(scheduler_job, capacities)

        names = arrival_order(jobs)
        widths = {name: jobs[name].job_info.width for name in names}
        assignment = weighted_closest_first(widths, capacities)
        machine_of = {piece: worker for worker, pieces in assignment.items() for piece in pieces}
        queue_one_at_a_time(jobs, {name: machine_of[name] for name in names})
        return jobs

    def _recut_oversized(
        self, scheduler_job: dict[str, SchedulerJobInfo], capacities: dict[str, int]
    ) -> dict[str, SchedulerJobInfo]:
        """Replace PreSchedule's pieces of each oversized parent by FitCut's own wire cut."""
        pieces_of: dict[int, list[str]] = defaultdict(list)
        parents: dict[int, JobInfo] = {}
        for name, job in scheduler_job.items():
            parent = job.job_info.parent_job
            if parent is not None and job.job_info.shot_parent is None:
                pieces_of[id(parent)].append(name)
                parents[id(parent)] = parent
        result: dict[str, SchedulerJobInfo] = {}
        replaced: dict[int, dict[str, SchedulerJobInfo]] = {}
        for key, parent in parents.items():
            children = self._cut(parent, capacities, scheduler_job[pieces_of[key][0]])
            if children is not None:
                replaced[key] = children
        emitted: set[int] = set()
        for name, job in scheduler_job.items():
            parent = job.job_info.parent_job
            parent_key = id(parent) if parent is not None else None
            if parent_key is not None and parent_key in replaced:
                if parent_key not in emitted:
                    result.update(replaced[parent_key])
                    emitted.add(parent_key)
            else:
                result[name] = job
        return result

    def _cut(
        self, parent: JobInfo, capacities: dict[str, int], template: SchedulerJobInfo
    ) -> dict[str, SchedulerJobInfo] | None:
        source = parent.require_circuit()
        circuit = source.remove_final_measurements(inplace=False) if source.num_clbits else source.copy()
        limit = max(capacities.values())
        gates, adjacency = gate_graph(circuit)
        record: dict[str, Any] = {"num_qubits": circuit.num_qubits}
        self.cuts[parent.job_name or ""] = record
        if not gates:
            record["kept_gate_cut"] = "no two-qubit gates"
            return None
        communities = constrained_communities(adjacency, max(limit // 2, 2), seed=self.seed)
        partitions = merge_partitions(communities, adjacency, circuit.num_qubits, capacities)
        gate_partition = [0] * len(gates)
        for p, members in enumerate(partitions):
            for g in members:
                gate_partition[g] = p
        marked, segment_parts = mark_wire_cuts(circuit, gate_partition)
        wires = sum(len(parts) - 1 for parts in segment_parts)
        labels = expanded_labels(marked, segment_parts, limit)
        record.update({"communities": len(communities), "partitions": len(partitions), "wire_cuts": wires})
        if labels is None or len(partitions) < 2:
            record["kept_gate_cut"] = "no partition into pieces that fit"
            return None
        saved = {f: getattr(parent, f) for f in ("children_jobs", "cutting_context", "cutting_overhead")}
        try:
            children = SchedulingCutterHelper.cut_marked_wires(parent, marked, labels)
        except CutBudgetExceeded as reason:
            for field, value in saved.items():
                setattr(parent, field, value)
            record["kept_gate_cut"] = str(reason)
            return None
        for child in children.values():
            child.depends_on = list(template.depends_on) if template.depends_on else None
        record["widths"] = sorted(c.job_info.width for c in children.values())
        return children
