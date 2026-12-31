"""QuCloud+'s qubit mapping: which physical qubits each program of a workload gets.

After Liu & Dou, "QuCloud+: A Holistic Qubit Mapping Scheme for Single/Multi-programming on
2D/3D NISQ Quantum Computers" (ACM TACO 2024, arXiv:2207.14483), Sec. 4.1-4.2:

    Alg. 1  involvement lists    `profile`: when each program qubit is in consecutive CNOTs
    4.2.1   hierarchy tree       `hierarchy_tree`: qubits merged into communities by the reward
                                 F = Q_merged - Q_origin + omega E V X                      (1)
    Alg. 2  qubit partition      `partition`: one community per program, densest program first
    Alg. 3  qubit allocation     `allocate`: program qubits onto the community's qubits

Algorithm numbers are those of the TACO article. The arXiv version also numbers the hierarchy
tree (Alg. 2), so its Alg. 3-6 are Alg. 2-5 here. Equation numbers and pseudocode lines are
those of the arXiv version (v1).

Q is the modularity, E the mean reliability (1 - error) of the links between the two
communities, V the mean readout reliability of their qubits. omega = 0.4, the paper's choice.

Choices where the paper leaves a step open, or where this environment differs:
- X, the reliability under crosstalk, is 1 and no pair of links counts as crosstalk-prone (the
  fourth sorting key of Alg. 2): the fake backends have no crosstalk data, and no algorithm
  here knows the engine's crosstalk factor.
- Only coupled communities are merged (E has no value for others).
- Alg. 2's first sorting key, the smallest average distance between two program qubits over all
  mappings, is taken over the connected sets of the program's width. A candidate must have
  such a set: after earlier programs took their qubits, a community can fall apart.
- Redundant qubits (a community can be larger than its program) are "added to adjacent
  communities": only the qubits the program is mapped to leave the tree.
- Alg. 3 sorts program qubits by the start of their first CNOT run; ties go to the longer run,
  the tuple's second value. "The most reliable SWAP paths" to the mapped qubits are weighted by
  the coupling strength (a pair that never interacts needs no path), then unweighted.
- X-SWAP (Alg. 4), the paper's router, is not reproduced: the engine's one compiler routes
  every algorithm's batches. It routes a batch as one circuit, so SWAPs between programs, which
  X-SWAP was made for, are possible.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

import rustworkx as rx
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from qsched.algorithms.placement import Device
from qsched.utils.circuits import NON_GATES

OMEGA = 0.4


@dataclass
class Profile:
    """What the mapping needs to know about a program (Alg. 1 and the coupling strength matrix)."""

    width: int
    density: float                                # two-qubit gates per program qubit
    involvement: dict[int, list[tuple[int, int]]]  # qubit -> (first gate set, CNOTs in a row) of each run
    strength: Counter[tuple[int, int]]            # two-qubit gates between each pair (lower index first)

    def partners(self, qubit: int) -> dict[int, int]:
        """The program qubits this one interacts with, and how often."""
        return {b if a == qubit else a: count for (a, b), count in self.strength.items() if qubit in (a, b)}


def profile(circuit: QuantumCircuit) -> Profile:
    """Alg. 1 on the shortest prefix of the circuit in which every qubit that has a CNOT is in one."""
    sets = _gate_sets(circuit)
    waiting = {q for gates in sets for gate in gates for q in gate}
    involvement: dict[int, list[tuple[int, int]]] = {q: [] for q in range(circuit.num_qubits)}
    strength: Counter[tuple[int, int]] = Counter()
    open_runs: set[int] = set()    # qubits of the gates in the paper's IG
    held: list[tuple[int, int]] = []
    for index, gates in enumerate(sets, start=1):
        if not waiting:
            break
        busy = {q for gate in gates for q in gate}
        for gate in gates:
            strength[gate] += 1
            for q in gate:
                if q in open_runs:
                    start, length = involvement[q][-1]
                    involvement[q][-1] = (start, length + 1)
                else:
                    involvement[q].append((index, 1))
        held = [gate for gate in held if not busy & set(gate)] + gates
        open_runs = {q for gate in held for q in gate}
        waiting -= busy
    total = sum(len(gates) for gates in sets)
    return Profile(circuit.num_qubits, total / circuit.num_qubits, involvement, strength)


def _gate_sets(circuit: QuantumCircuit) -> list[list[tuple[int, int]]]:
    """The circuit's two-qubit gates, in layers that can run in parallel (one-qubit gates left out)."""
    only = QuantumCircuit(circuit.num_qubits)
    for instruction in circuit.data:
        if len(instruction.qubits) == 2 and instruction.operation.name not in NON_GATES:
            only.cx(*(circuit.find_bit(q).index for q in instruction.qubits))
    dag = circuit_to_dag(only)
    index = {bit: i for i, bit in enumerate(only.qubits)}
    return [[_pair(*(index[q] for q in node.qargs)) for node in layer["graph"].op_nodes()] for layer in dag.layers()]


def _pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


# ---------------------------------------------------------------------- hierarchy tree


@dataclass
class Community:
    """A node of the hierarchy tree: a candidate region."""

    qubits: set[int]
    children: tuple[Community, ...] = ()
    parent: Community | None = field(default=None, repr=False)

    def path_up(self) -> list[Community]:
        """This community and every larger one it is part of."""
        path, node = [], self
        while node is not None:
            path.append(node)
            node = node.parent   # type: ignore[assignment]
        return path


def hierarchy_tree(device: Device, omega: float = OMEGA) -> list[Community]:
    """Sec. 4.2.1: the leaves (one per qubit) of the tree of merged communities."""
    leaves = [Community({q}) for q in device.graph.node_indices()]
    links = [_pair(a, b) for a, b in device.graph.edge_list()]
    degree = {q: device.graph.degree(q) for q in device.graph.node_indices()}
    roots = list(leaves)
    while len(roots) > 1:
        best: tuple[float, int, int] | None = None
        for i, j in combinations(range(len(roots)), 2):
            reward = _reward(roots[i].qubits, roots[j].qubits, device, links, degree, omega)
            if reward is not None and (best is None or reward > best[0]):
                best = (reward, i, j)
        if best is None:
            break   # the device is not connected
        _, i, j = best
        merged = Community(roots[i].qubits | roots[j].qubits, (roots[i], roots[j]))
        roots[i].parent = roots[j].parent = merged
        roots = [r for k, r in enumerate(roots) if k not in (i, j)] + [merged]
    return leaves


def _reward(
    first: set[int], second: set[int], device: Device, links: list[tuple[int, int]], degree: dict[int, int], omega: float
) -> float | None:
    """F of Eq. (1); None if no link joins the two communities."""
    between = [(a, b) for a, b in links if (a in first and b in second) or (a in second and b in first)]
    if not between:
        return None
    ends = 2 * len(links)
    gain = len(between) / len(links) - 2 * (sum(degree[q] for q in first) / ends) * (sum(degree[q] for q in second) / ends)
    links_reliability = sum(1 - device.link_error(a, b) for a, b in between) / len(between)
    qubits = first | second
    readout_reliability = sum(1 - device.readout_error(q) for q in qubits) / len(qubits)
    return gain + omega * links_reliability * readout_reliability


# ---------------------------------------------------------------------- partition and allocation


def map_workload(
    circuits: dict[str, QuantumCircuit], device: Device, tree: list[Community]
) -> dict[str, tuple[int, ...]] | None:
    """Alg. 2 and 3: the layout of every program, or None if they do not fit the device together.

    `tree` is the device's `hierarchy_tree`; it is left as it is, so one tree serves every workload.
    """
    profiles = {name: profile(circuit) for name, circuit in circuits.items()}
    everything = set(device.graph.node_indices())
    if len(profiles) == 1:
        return {name: allocate(program, everything, device) for name, program in profiles.items()}

    leaves = copy.deepcopy(tree)
    layouts: dict[str, tuple[int, ...]] = {}
    for name in sorted(profiles, key=lambda n: -profiles[n].density):   # stable: ties keep the given order
        community = partition(profiles[name].width, leaves, device)
        if community is None:
            return None
        layouts[name] = allocate(profiles[name], _largest_part(community.qubits, device), device)
        _take(set(layouts[name]), community, leaves, device)
    return {name: layouts[name] for name in circuits}


def partition(width: int, leaves: list[Community], device: Device) -> Community | None:
    """The best community for a program of this width (the body of Alg. 2's loop)."""
    candidates: dict[int, tuple[tuple[float, int, float], Community]] = {}
    for leaf in leaves:
        if not leaf.qubits:
            continue
        for node in leaf.path_up():
            if id(node) in candidates:
                break
            distance = _smallest_mean_distance(node.qubits, width, device)
            if distance is not None:
                candidates[id(node)] = ((distance, len(node.qubits), _mean_error(node.qubits, device)), node)
                break
    if not candidates:
        return None
    return min(candidates.values(), key=lambda c: c[0])[1]


def _smallest_mean_distance(qubits: set[int], width: int, device: Device) -> float | None:
    """Alg. 2's first sorting key; None if the community has no connected set of this width."""
    if width == 1:
        return 0.0 if qubits else None
    inside = [region for region in device.regions(width) if region <= qubits] if len(qubits) >= width else []
    pairs = width * (width - 1) / 2
    return min(
        (sum(device.distances[a][b] for a, b in combinations(sorted(region), 2)) / pairs for region in inside),
        default=None,
    )


def _largest_part(qubits: set[int], device: Device) -> set[int]:
    """The community, or its largest connected part if earlier programs took it apart."""
    parts, left = [], set(qubits)
    while left:
        part = {min(left)}
        while grown := device.neighbours(part) & left - part:
            part |= grown
        parts.append(part)
        left -= part
    return max(parts, key=len)


def _mean_error(qubits: set[int], device: Device) -> float:
    """Mean calibrated error of a community's links and readouts."""
    errors = [device.readout_error(q) for q in sorted(qubits)]
    errors += [device.link_error(a, b) for a, b in device.graph.edge_list() if a in qubits and b in qubits]
    return sum(errors) / len(errors)


def _take(used: set[int], community: Community, leaves: list[Community], device: Device) -> None:
    """Remove a program's qubits from the tree, then the qubits of a sibling they cut off (Alg. 2, 16-20)."""
    nodes = {id(node): node for leaf in leaves for node in leaf.path_up()}
    for node in nodes.values():
        node.qubits -= used
    parent = community.parent
    if parent is None:
        return
    sibling = next(child for child in parent.children if child is not community)
    free = {q for leaf in leaves for q in leaf.qubits}
    if sibling.qubits and not device.neighbours(sibling.qubits) & free:
        for node in parent.path_up():
            node.qubits -= sibling.qubits
        sibling.parent = None


def allocate(program: Profile, community: set[int], device: Device) -> tuple[int, ...]:
    """Alg. 3: the physical qubit of each program qubit, within the community."""
    degree = {q: len(device.neighbours([q]) & community) for q in sorted(community)}
    error = {q: _mean_link_error(q, community, device) for q in degree}
    pending = sorted(range(program.width), key=lambda q: _first_run(program, q))
    first = pending.pop(0)
    able = [q for q in degree if degree[q] >= len(program.partners(first))]
    if able:
        start = min(able, key=lambda q: error[q])
    else:
        start = min(degree, key=lambda q: 1 / (degree[q] * (1 - error[q])) if degree[q] else math.inf)
    mapped = {first: start}
    paths = _path_reliability(community, device)
    for qubit in pending:
        mapped[qubit] = _next_qubit(program.partners(qubit), mapped, community, paths, device)
    return tuple(mapped[q] for q in range(program.width))


def _first_run(program: Profile, qubit: int) -> tuple[float, int]:
    """Sorting key of Alg. 3: start of the qubit's first CNOT run, then the longer run (no CNOT: last)."""
    runs = program.involvement[qubit]
    return (runs[0][0], -runs[0][1]) if runs else (math.inf, 0)


def _next_qubit(
    partners: dict[int, int], mapped: dict[int, int], community: set[int], paths: dict[int, dict[int, float]], device: Device
) -> int:
    """The free neighbour of the mapped qubits with the most reliable paths to them (Alg. 3, 15-16)."""
    free = community - set(mapped.values())
    options = sorted(device.neighbours(mapped.values()) & free)

    def reliability(physical: int) -> tuple[float, float]:
        to = {q: paths[physical][where] for q, where in mapped.items()}
        return sum(partners.get(q, 0) * r for q, r in to.items()), sum(to.values())

    return max(options, key=reliability)


def _mean_link_error(qubit: int, community: set[int], device: Device) -> float:
    links = [device.link_error(qubit, n) for n in sorted(device.neighbours([qubit]) & community)]
    return sum(links) / len(links) if links else 1.0


def _path_reliability(community: set[int], device: Device) -> dict[int, dict[int, float]]:
    """Log of the product of link reliabilities on the most reliable path between two qubits."""
    graph = rx.PyGraph(multigraph=False)
    node = {q: graph.add_node(q) for q in sorted(community)}
    for a, b in device.graph.edge_list():
        if a in node and b in node:
            graph.add_edge(node[a], node[b], -math.log(max(1 - device.link_error(a, b), 1e-12)))
    back = {i: q for q, i in node.items()}
    lengths = rx.all_pairs_dijkstra_path_lengths(graph, float)
    return {
        back[i]: {back[i]: 0.0, **{back[j]: -length for j, length in row.items()}}
        for i, row in lengths.items()
    }
