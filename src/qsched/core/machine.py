"""Domain models for quantum hardware machines and characteristics."""

from __future__ import annotations

from dataclasses import dataclass

from qiskit.providers import BackendV2

from qsched.backends import default_rep_delay

# Error multiplier k for a two-qubit gate running alongside a neighbouring one
# (pipeline/execution/crosstalk.py). An assumption: the fake backends have no crosstalk data.
DEFAULT_CROSSTALK_FACTOR = 2.0
# Qiskit preset pass manager level used to compile for the machine
DEFAULT_OPTIMIZATION_LEVEL = 1


@dataclass
class MachineCharacteristic:
    """Represents a quantum machine, its backend instance, and qubit capacity.

    rep_delay is the wait between shots, in seconds. Left as None, it is read from
    the backend (default_rep_delay), so every way of building a machine charges it.
    crosstalk_factor is the error multiplier k of the conditional crosstalk model;
    1.0 turns crosstalk off. optimization_level is the Qiskit preset pass manager level
    (0-3) that every compilation for this machine uses, the engine's and the estimates'.
    batch_overhead is the fixed time, in seconds, that every batch takes on top of its shots
    (loading the program, resetting the control electronics); 0 leaves it out.
    """

    name: str
    quantum_machine: BackendV2
    capacity: int
    rep_delay: float | None = None
    crosstalk_factor: float = DEFAULT_CROSSTALK_FACTOR
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL
    batch_overhead: float = 0.0

    def __post_init__(self) -> None:
        if self.rep_delay is None:
            self.rep_delay = default_rep_delay(self.quantum_machine)
        if self.rep_delay < 0:
            raise ValueError(f"rep_delay must be non-negative seconds, got {self.rep_delay}.")
        if self.crosstalk_factor < 1.0:
            raise ValueError(f"crosstalk_factor must be >= 1, got {self.crosstalk_factor}.")
        if self.optimization_level not in (0, 1, 2, 3):
            raise ValueError(f"optimization_level must be 0-3, got {self.optimization_level}.")
        if self.batch_overhead < 0:
            raise ValueError(f"batch_overhead must be non-negative seconds, got {self.batch_overhead}.")

    @property
    def usable_qubits(self) -> int:
        """Widest circuit the machine runs: its capacity, or its backend's width if smaller."""
        return min(self.capacity, getattr(self.quantum_machine, "num_qubits", self.capacity))
