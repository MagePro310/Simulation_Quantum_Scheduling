"""MTMB: load-dependent multi-programming around the longest-waiting circuit.

After Zheng, Xv, Yue, Du, Wang & Shan, "A Novel Scheduling Framework for Multi-Programming
Quantum Computing in Cloud Environment" (Computers, Materials & Continua 79(2), 2024, doi
10.32604/cmc.2024.048956; the paper gives no code). Each round takes jobs from the user submission
queue and adds one batch to a backend's queue, until the submission queue is empty (Sec. 4):

1. Parallelism selector (Sec. 4.1). The longest-waiting circuit is the main circuit. The others
   are ranked by (|depth - main depth|, qubits, multi-qubit gates), least first, and the top K
   may join it. K depends on the load (Sec. 5.1.5): 6 if the backend queues hold more than twice
   as many tasks as the submission queue, 2 if they hold no more than it, else 4.
2. Hardware selector (Sec. 4.2). Of the backends with enough qubits for the main circuit, the
   one with the shortest queue.
3. Mapping optimizer (Sec. 4.3). The main circuit is mapped first, then the others, those with
   more two-qubit gates before those with fewer. Qubits are chosen greedily by
       SCORE = W1 D + W2 S + W3 M,   W = 0.4, 0.3, 0.3,
   D, S, M = fidelity of two-qubit gates, one-qubit gates and measurement. Qubits within
   n = 1 hop of a mapped circuit are then closed to the circuits after it (physical buffer).

Choices where the paper leaves a value open or assumes a setting this benchmark lacks:
- Batch: the paper's circuits arrive one after another. Here they are all in the submission queue
  before anything runs, so a backend's queue holds every job already sent to it.
- K counts the circuits besides the main one, as in Sec. 4 ("the K circuits with the highest rank
  are selected and fed into the hardware selector along with the main circuit"). Sec. 5.2.4 counts
  the main circuit too ("When K = 1, no multi-programming technique is used"). The tasks
  waiting in the submission queue include the main circuit.
- A circuit that finds no room beside the others goes back to its old position in the
  submission queue; the paper says what follows a failed mapping for the main circuit only (try the
  next backend). The main circuit's own mapping cannot fail here: it comes first, on an
  empty, connected device with enough qubits. It takes the best region even if that leaves no
  room for the others: on a line of five qubits a pair in the middle shuts out every other pair.
- Queuing time is estimated "based on two features: the queue length and the number of quantum
  circuits running in the queue", with no formula. Here backends are compared by queue length
  in circuit executions (a batch counts once per QPD subexperiment it runs, so once without
  cutting), then by the number of circuits queued, then by input order.
- The regions SCORE compares are the connected sets of as many free qubits as the circuit has; D, S and M
  are averages over a region's links and qubits (one-qubit circuits: no D). The paper does not say
  which of the region's qubits each circuit qubit gets: the compiler chooses, on the device cut
  down to the region (`placement.region_layout`, as for ResourceAware).
- Depth and gate counts are those of the circuit before compilation, as the paper reads them from
  "the circuit's properties".
- `qubit_placement=False` leaves the qubits to Qiskit; a circuit then joins a batch if the machine
  has room for it and n more qubits. So do machines without calibration data.

Notation in the code:
    K                `_partners_allowed(queued, waiting)`; its values: `LOAD_LEVELS`
    main circuit     `waiting[0]` in `execute`;  ranking of the others: `_ranked`
    queuing time     `_Queue.length`, `_Queue.circuits`
    SCORE, W         `_score(device, region)`, `weights`;  n: `buffer_hops`
    mapping          `_map` (a batch), `_ranked_regions` (one circuit)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from qiskit import QuantumCircuit

from qsched.algorithms.common import arrival_order, queue_batches
from qsched.algorithms.estimators import fitting_machines, representative_circuit
from qsched.algorithms.placement import Device, region_layout
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.utils.circuits import NON_GATES
from qsched.utils.timing import num_circuit_runs

# K under low load, in between, and under high load (Sec. 5.1.5)
LOAD_LEVELS = (2, 4, 6)


def multi_qubit_gates(circuit: QuantumCircuit) -> int:
    """Gates on two or more qubits, barriers left out."""
    return sum(len(i.qubits) >= 2 and i.operation.name not in NON_GATES for i in circuit.data)


@dataclass
class _Features:
    """What the parallelism selector knows of a job, before compilation."""

    depth: int
    qubits: int
    gates: int    # multi-qubit gates


def _features(info: JobInfo) -> _Features:
    circuit = representative_circuit(info)
    return _Features(circuit.depth(), circuit.num_qubits, multi_qubit_gates(circuit))


@dataclass
class _Queue:
    """What waits at one backend."""

    batches: list[list[str]] = field(default_factory=list)
    length: int = 0      # circuit executions
    circuits: int = 0


@register_algorithm("MTMB")
class MTMB:
    """The oldest circuit plus up to K similar ones, on the backend with the shortest queue."""

    def __init__(
        self,
        weights: Sequence[float] = (0.4, 0.3, 0.3),
        buffer_hops: int = 1,
        parallelism: int | None = None,
        qubit_placement: bool = True,
    ) -> None:
        """Configure MTMB; the defaults are the paper's.

        Args:
            weights: W1, W2, W3 of the two-qubit, one-qubit and measurement fidelity in SCORE.
            buffer_hops: n, the hops around a mapped circuit no other circuit may use.
            parallelism: A fixed K (0: no multi-programming) instead of the load-dependent one.
            qubit_placement: False leaves each batch's qubits to Qiskit.
        """
        if len(weights) != 3 or min(weights) < 0 or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError(f"weights must be three numbers >= 0 whose sum is 1, got {weights}.")
        if buffer_hops < 0:
            raise ValueError(f"buffer_hops must be >= 0, got {buffer_hops}.")
        if parallelism is not None and parallelism < 0:
            raise ValueError(f"parallelism must be >= 0 or None, got {parallelism}.")
        self.weights = tuple(float(w) for w in weights)
        self.buffer_hops = int(buffer_hops)
        self.parallelism = parallelism
        self.qubit_placement = bool(qubit_placement)
        self.rounds: list[tuple[str, tuple[str, ...], int]] = []   # (backend, its new batch, K)

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Empty the submission queue one batch at a time, then queue the batches on their backends."""
        self._jobs, self._machines = scheduler_job, machines
        self._features = {name: _features(job.job_info) for name, job in scheduler_job.items()}
        self._devices = Device.of(machines) if self.qubit_placement else {}
        self._regions: dict[tuple[str, int], list[frozenset[int]]] = {}
        self.rounds = []

        queues = {name: _Queue() for name in machines}
        waiting = arrival_order(scheduler_job)
        while waiting:
            allowed = self._partners_allowed(sum(q.circuits for q in queues.values()), len(waiting))
            partners = self._ranked(waiting[0], waiting[1:])[:allowed]
            backend = self._shortest_queue(waiting[0], queues)
            batch = self._map(waiting[0], partners, backend)
            self._enqueue(queues[backend], batch)
            self.rounds.append((backend, tuple(batch), allowed))
            waiting = [name for name in waiting if name not in batch]

        for backend, queue in queues.items():
            queue_batches(scheduler_job, backend, queue.batches)
        return scheduler_job

    # ------------------------------------------------------------------
    # Parallelism selector (Sec. 4.1)
    # ------------------------------------------------------------------

    def _partners_allowed(self, queued: int, waiting: int) -> int:
        """K, from the jobs in the backend queues and those in the submission queue."""
        if self.parallelism is not None:
            return self.parallelism
        low, middle, high = LOAD_LEVELS
        if queued > 2 * waiting:
            return high
        return low if queued <= waiting else middle

    def _ranked(self, main: str, others: list[str]) -> list[str]:
        """The other waiting jobs, best partner of the main one first (ties: queue order)."""
        depth = self._features[main].depth

        def rank(name: str) -> tuple[int, int, int]:
            job = self._features[name]
            return abs(job.depth - depth), job.qubits, job.gates

        return sorted(others, key=rank)

    # ------------------------------------------------------------------
    # Hardware selector (Sec. 4.2)
    # ------------------------------------------------------------------

    def _shortest_queue(self, main: str, queues: dict[str, _Queue]) -> str:
        """The backend with the shortest queue among those the main circuit fits."""
        candidates = fitting_machines(main, self._jobs[main], self._machines, "MTMB")
        return min(candidates, key=lambda name: (queues[name].length, queues[name].circuits))

    def _enqueue(self, queue: _Queue, batch: list[str]) -> None:
        queue.batches.append(batch)
        # Cut subcircuits run their subexperiments side by side, so a batch lasts as its longest job
        queue.length += max(num_circuit_runs(self._jobs[name]) for name in batch)
        queue.circuits += len(batch)

    # ------------------------------------------------------------------
    # Mapping optimizer (Sec. 4.3)
    # ------------------------------------------------------------------

    def _map(self, main: str, partners: list[str], backend: str) -> list[str]:
        """The jobs that get qubits on the backend, the main one first; sets their layouts."""
        # stable: partners with as many gates keep the selector's order
        order = [main, *sorted(partners, key=lambda name: -self._features[name].gates)]
        free = self._machines[backend].usable_qubits
        closed: set[int] = set()   # qubits in use or in a buffer
        batch: list[str] = []
        for name in order:
            width = self._features[name].qubits
            if width > free:
                continue
            if backend in self._devices:
                device = self._devices[backend]
                region = next((r for r in self._ranked_regions(backend, width) if closed.isdisjoint(r)), None)
                if region is None:
                    continue
                self._jobs[name].initial_layout = region_layout(self._jobs[name].job_info, region, device)
                closed |= self._with_buffer(region, device)
                free -= width
            else:
                free -= width + self.buffer_hops
            batch.append(name)
        return batch

    def _with_buffer(self, region: frozenset[int], device: Device) -> set[int]:
        """The region and every qubit within `buffer_hops` of it."""
        around = set(region)
        for _ in range(self.buffer_hops):
            around |= device.neighbours(around)
        return around

    def _ranked_regions(self, backend: str, width: int) -> list[frozenset[int]]:
        """The backend's connected regions of `width` qubits, highest SCORE first."""
        if (backend, width) not in self._regions:
            device = self._devices[backend]
            self._regions[backend, width] = sorted(device.regions(width), key=lambda r: -self._score(device, r))
        return self._regions[backend, width]

    def _score(self, device: Device, region: frozenset[int]) -> float:
        """SCORE = W1 D + W2 S + W3 M of a region (Eq. 1), on average gate and readout fidelities."""
        links = [error for link, error in device.link_errors.items() if region.issuperset(link)]
        two_qubit = 1 - sum(links) / len(links) if links else 0.0
        one_qubit = 1 - sum(device.error("sx", (q,)) for q in region) / len(region)
        measurement = 1 - sum(device.readout_error(q) for q in region) / len(region)
        w1, w2, w3 = self.weights
        return w1 * two_qubit + w2 * one_qubit + w3 * measurement
