"""Labelled circuits for training FidelityGNN's predictor (Fulginiti et al., arXiv:2609.09980).

The paper trains on 17,056 MQT Bench circuits (35 categories, augmented), each labelled
with Eq. 1 on each device: the product of (1 - calibrated error) over the circuit
compiled for it. Here the devices are every backend of `experiments/generate.yaml`, and
the label is `estimators.success_probability` on the engine's own compilation. That is
the same function the FidelityGNN algorithm's "exact" predictor uses.

The corpus has three categories:
- mqt/<family>: every MQT Bench family at 2-7 qubits (no job or cut piece is wider), as the
  pipeline loads it (INDEP, expanded to 1- and 2-qubit gates, measured).
- random: Qiskit random circuits of 2-7 qubits and depth 1-40, which augment the corpus
  (the paper adds variants to MQT Bench). Each is seeded by its index.
- subcircuit: the circuit a cut subcircuit runs per shot (its first subexperiment). These
  come from the jobs the mandatory cut makes in training workloads (seeds 10000+), the
  pieces the algorithm will see.

A device the circuit does not fit gets no label (NaN); the loss skips it.
"""

from __future__ import annotations

import contextlib
import functools
import io
import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
from qiskit import QuantumCircuit

from qsched.log import get_logger

if TYPE_CHECKING:
    from qsched.core.machine import MachineCharacteristic

logger = get_logger(__name__)

MAX_QUBITS = 7
MIN_QUBITS = 2
MAX_OPERATIONS = 3000  # leave out MQT circuits too deep to be worth scheduling on 5-7 qubit devices


def matrix_devices() -> list[str]:
    """Backend class names of every machine set in the matrix, in first-seen order."""
    from qsched.matrix import load_matrix

    names: list[str] = []
    for machines in load_matrix()["machine_sets"].values():
        names += [n for n in machines if n not in names]
    return names


@functools.lru_cache(maxsize=1)
def _machines(classes: tuple[str, ...]) -> dict[str, MachineCharacteristic]:
    """MachineCharacteristic per backend, built as the input phase builds them (cached per process)."""
    from qsched.core.schedule_result import ResultOfSchedule
    from qsched.pipeline.input.input_phase import InputPhase

    config = {"workload": {"benchmark": "ghz", "jobs": {"j": {"qubits": 2}}}, "machines": list(classes)}
    with contextlib.redirect_stdout(io.StringIO()):
        _, machines = InputPhase(config=config).create_input(ResultOfSchedule())
    return machines


def device_names(classes: list[str]) -> list[str]:
    """Backend names (the machines dict keys, e.g. fake_belem) of the backend classes."""
    return list(_machines(tuple(classes)))


def label(circuit: QuantumCircuit, classes: tuple[str, ...]) -> list[float]:
    """Eq. 1 on every device: success probability of the circuit compiled for it."""
    from qsched.algorithms.estimators import compile_alone, fits, success_probability
    from qsched.core.job import JobInfo

    info = JobInfo(job_name="c", circuit=circuit, num_qubits=circuit.num_qubits)
    values = []
    for machine in _machines(classes).values():
        if not fits(info, machine):
            values.append(math.nan)
            continue
        compiled = compile_alone(info, machine)
        values.append(success_probability(compiled, machine.quantum_machine.target))
    return values


def label_item(item: tuple[str, str, QuantumCircuit], classes: tuple[str, ...]) -> list[float]:
    """`label` of a (name, category, circuit) corpus entry; a picklable worker function."""
    return label(item[2], classes)


def mqt_circuits() -> list[tuple[str, str, QuantumCircuit]]:
    """(name, category, circuit) for every MQT Bench family and size that loads."""
    from mqt.bench.benchmarks import get_available_benchmark_names

    from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit

    out = []
    for family in get_available_benchmark_names():
        for n in range(MIN_QUBITS, MAX_QUBITS + 1):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    circuit = load_benchmark_circuit(family, n)
            except Exception as err:  # family undefined at this size
                logger.debug("No MQT Bench circuit %s at %d qubits (%s: %s)", family, n, type(err).__name__, err)
                continue
            if circuit.num_qubits <= MAX_QUBITS and circuit.size() <= MAX_OPERATIONS:
                out.append((f"{family}_{circuit.num_qubits}", f"mqt/{family}", circuit))
    return out


def random_circuits(count: int, seed: int = 0) -> list[tuple[str, str, QuantumCircuit]]:
    """`count` random circuits of 2-7 qubits, measured, as (name, category, circuit)."""
    from qiskit.circuit.random import random_circuit

    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        n = int(rng.integers(MIN_QUBITS, MAX_QUBITS + 1))
        depth = int(rng.integers(1, 41))
        circuit = random_circuit(n, depth, max_operands=2, measure=True, seed=seed * 1_000_003 + i)
        out.append((f"random_{i}", "random", circuit))
    return out


def subcircuits(seeds: Iterable[int]) -> list[tuple[str, str, QuantumCircuit]]:
    """Per-shot circuits of the subcircuits the mandatory cut makes in the given workloads."""
    from qsched.algorithms.estimators import representative_circuit
    from qsched.algorithms.learned.ml.workloads import build_workload, load_training_workloads, sample_config

    workloads, out, seen = load_training_workloads(), [], set()
    for seed in seeds:
        config = sample_config(seed, workloads)
        jobs, _ = build_workload(config)
        for name, job in jobs.items():
            info = job.job_info
            if info.parent_job is None:
                continue
            circuit = representative_circuit(info)
            key = (config["workload"]["benchmark"], info.parent_job.num_qubits, circuit.num_qubits, str(circuit.count_ops()))
            if key not in seen:
                seen.add(key)
                out.append((f"{config['workload']['benchmark']}_s{seed}_{name}", "subcircuit", circuit))
    return out


def stratified_split(
    labels: np.ndarray, seed: int = 0, test: float = 0.3, validation: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The paper's split: stratified on circuit quality (mean label, deciles), 30% test,
    the remaining 70% split 80/20 into training and validation. Returns index arrays."""
    quality = np.nanmean(labels, axis=1)
    edges = np.quantile(quality, np.linspace(0, 1, 11)[1:-1])
    strata = np.digitize(quality, edges)
    rng = np.random.default_rng(seed)
    train, val, held = [], [], []
    for stratum in np.unique(strata):
        members = rng.permutation(np.flatnonzero(strata == stratum))
        n_test = round(test * len(members))
        pool = members[n_test:]
        n_val = round(validation * len(pool))
        held += list(members[:n_test])
        val += list(pool[:n_val])
        train += list(pool[n_val:])
    return np.array(sorted(train)), np.array(sorted(val)), np.array(sorted(held))
