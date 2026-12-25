"""Record what a simulation run was made from, so results can be traced and compared."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable, Mapping
from importlib import metadata

from qsched.core.job import JobInfo
from qsched.core.machine import DEFAULT_OPTIMIZATION_LEVEL, MachineCharacteristic
from qsched.paths import PROJECT_ROOT

TRACKED_PACKAGES = (
    "matplotlib",
    "mqt.bench",
    "numpy",
    "qiskit",
    "qiskit-addon-cutting",
    "qiskit-aer",
    "qiskit-ibm-runtime",
    "scipy",
)


def workload_fingerprint(
    jobs: dict[str, JobInfo],
    benchmark: str,
    machine_names: Mapping[str, MachineCharacteristic] | Iterable[str],
) -> str:
    """Hash the actual jobs and machines; machine order counts because it affects first fit.

    Given the machines dict (name -> MachineCharacteristic), each machine's rep_delay,
    crosstalk_factor, optimization_level and batch_overhead are hashed too: they set the time,
    the noise and the compiled circuits, so runs with different values don't compare.
    """
    payload: dict[str, object] = {
        "benchmark": benchmark,
        "jobs": {
            name: [job.num_qubits, job.shots, job.arrival_time, job.priority]
            for name, job in sorted(jobs.items())
        },
        "machines": list(machine_names),
    }
    if isinstance(machine_names, Mapping):
        payload["rep_delays"] = {name: m.rep_delay for name, m in machine_names.items()}
        payload["crosstalk_factors"] = {name: m.crosstalk_factor for name, m in machine_names.items()}
        levels = {name: m.optimization_level for name, m in machine_names.items()}
        if any(level != DEFAULT_OPTIMIZATION_LEVEL for level in levels.values()):
            # Only when it differs from the default, so existing fingerprints stay the same
            payload["optimization_levels"] = levels
        overheads = {name: m.batch_overhead for name, m in machine_names.items()}
        if any(overheads.values()):
            payload["batch_overheads"] = overheads  # likewise
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def dependency_versions() -> dict[str, str]:
    """Return installed versions of the packages that affect simulation results."""
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def git_commit() -> str:
    """Return the current commit, marked '-dirty' if the source tree has local changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        changes = git("status", "--porcelain", "--", "src", "configs")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if changes else commit
