"""The run store: every simulated run once, whatever experiments use it.

A run is identified by what it computes, its algorithm and its full SimulationConfig
(`run_key`), not by the experiment that asked for it. run_experiments.py fills the store
and collect.py picks each experiment's runs out of it.

    <store>/runs.csv            one row per attempt; the last row of a key counts
    <store>/configs/<key>.yaml  json/<key>.json  logs/<key>.log  gantt/<key>.png
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from qsched.cli.batch import RESULT_HEADERS
from qsched.core.simulation_config import SimulationConfig

csv.field_size_limit(sys.maxsize)  # batches_json: 95 000 characters with 64 jobs on 6 machines, the default limit is 131 072

# workers and host say how a run was timed: wall-clock timings compare only between runs
# that share them
HEADERS = ["run_key", *RESULT_HEADERS, "wall_time_s", "workers", "host"]


# Settings added after runs had been stored. At their default they change nothing, so they are
# left out of a run's identity and the runs stored before keep their key.
LATER_SETTINGS = (("scheduling", "cut_shots"), ("execution", "batch_overhead"))


def run_key(algorithm: str, config: dict) -> str:
    """Identify a run by its algorithm and its config with every default filled in.

    `batch` (reporting) and `execution.timeout` (a limit on the process, which the
    simulation never reads) don't change a result, so they are left out.
    """
    identity = SimulationConfig.from_dict(config).to_dict()
    del identity["batch"], identity["execution"]["timeout"]
    defaults = SimulationConfig().to_dict()
    for section, name in LATER_SETTINGS:
        if identity[section][name] == defaults[section][name]:
            del identity[section][name]
    encoded = json.dumps(identity, sort_keys=True).encode("utf-8")
    return f"{algorithm}__{hashlib.sha256(encoded).hexdigest()[:16]}"


def unique_runs(runs: list[dict]) -> list[dict]:
    """The first run of each key: what has to be simulated for all of `runs`."""
    first: dict[str, dict] = {}
    for run in runs:
        first.setdefault(run["run_key"], run)
    return list(first.values())


def lost_jobs(row: dict) -> int:
    """Jobs the engine lost: failed or blocked, apart from PreSchedule's rejections.

    A schedule cannot lose a job by itself (one it cannot run raises, one no cut within
    budget makes fit is rejected), so a lost job means a batch or a reconstruction failed
    in the engine, such as Aer failing a circuit: an error to compute again, not a result.
    """
    def count(name: str) -> int:
        return int(float(row.get(name) or 0))

    return count("failed_jobs") - count("rejected_jobs") + count("blocked_jobs")


def succeeded(row: dict | None) -> bool:
    """The run is in the store (its row is not None), finished, and lost no job (see lost_jobs).

    Checking the jobs too makes runs stored before run_experiments.py recorded lost jobs
    as FAILED pending again.
    """
    return row is not None and row["process_status"] == "SUCCESS" and lost_jobs(row) == 0


class RunStore:
    """The store in one directory (see the module docstring)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.csv_path = root / "runs.csv"

    def rows(self) -> dict[str, dict]:
        """The last attempt of each run, by run key; empty if the store does not exist yet."""
        if not self.csv_path.is_file():
            return {}
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            return {row["run_key"]: row for row in csv.DictReader(f)}

    def append(self, row: dict) -> None:
        """Add one attempt."""
        self.root.mkdir(parents=True, exist_ok=True)
        new = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HEADERS, restval="")
            if new:
                writer.writeheader()
            writer.writerow(row)

    def file(self, folder: str, key: str, suffix: str) -> Path:
        """Path of one of a run's files, its folder created."""
        path = self.root / folder / f"{key}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the store: two writers would simulate the same runs and mix their rows."""
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / ".lock", "w", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"another run_experiments.py is writing to {self.root}") from None
            yield
