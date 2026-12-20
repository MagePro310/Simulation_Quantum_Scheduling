"""Facts about Qiskit circuits that the pipeline and the algorithms both rely on."""

from __future__ import annotations

# Operations that are not gates: left out of gate counts, gate depths and cut placement
NON_GATES = frozenset({"barrier", "delay", "measure", "reset"})
