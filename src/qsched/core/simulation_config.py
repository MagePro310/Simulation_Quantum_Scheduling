"""Centralized simulation configuration dataclasses for quantum scheduling.

Provides a Single Source of Truth (SSOT) for all workload, machine,
scheduling, execution, and batch parameters, loaded from YAML or JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from qsched.core.machine import DEFAULT_CROSSTALK_FACTOR, DEFAULT_OPTIMIZATION_LEVEL
from qsched.paths import DEFAULT_CONFIG_PATH

VALID_CUTTING_POLICIES = {"greedy", "half"}
VALID_CUT_TYPES = {"gate", "wire", "auto"}
VALID_CUT_SHOTS = {"job", "gamma"}
VALID_QUEUE_POLICIES = {"strict", "backfill"}
VALID_OPTIMIZATION_LEVELS = {0, 1, 2, 3}

DEFAULT_MACHINES = ("FakeBelemV2", "FakeBogotaV2")
# batch.algorithms when a config gives none: a subset of 14 core algorithms for quick
# interactive batches (all 28 registered ones: `qsched-run --list`)
DEFAULT_ALGORITHMS = (
    "FFD", "FFD_v2", "Adaptive_FFD", "LPT", "QGroup", "QuFlex", "MILQ", "SCIM_MILQ_Meta", "SCIM_MILQ_RL",
    "QCOEM", "ResourceAware", "FidelityGNN", "Qonductor", "QOS",
)


def _given(data: dict[str, Any] | None, casts: dict[str, Any]) -> dict[str, Any]:
    """The keys of a config section that are present (and not null), each through its cast.

    The missing ones are left to the dataclass field defaults, so every default is written
    once, on its field.
    """
    data = data or {}
    return {name: cast(data[name]) for name, cast in casts.items() if data.get(name) is not None}


def _algorithm_params(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(name): dict(params or {}) for name, params in data.items()}


# One entry of `workload.jobs`: {qubits, shots, arrival_time, priority} (missing keys use
# defaults), the same as a list [qubits, shots, arrival_time, priority] with trailing
# items optional, or qubits alone (InputPhase's parse_job_spec reads it)
type JobSpec = dict[str, float] | list[float] | tuple[float, ...] | int


@dataclass
class WorkloadConfig:
    """Configuration for circuit jobs workload."""

    benchmark: str = "ghz"
    jobs: dict[str, JobSpec] = field(
        default_factory=lambda: {
            "job1": {"qubits": 2, "shots": 1024, "arrival_time": 0, "priority": 1},
            "job2": {"qubits": 2, "shots": 1024, "arrival_time": 0, "priority": 1},
            "job3": {"qubits": 3, "shots": 1024, "arrival_time": 0, "priority": 1},
            "job4": {"qubits": 7, "shots": 1024, "arrival_time": 0, "priority": 1},
        }
    )
    generator: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.benchmark:
            raise ValueError("Workload benchmark name must not be empty.")
        if not self.jobs and not self.generator:
            raise ValueError(
                "Workload configuration must specify either 'jobs' (explicit circuit list) "
                "or 'generator' (automated circuit synthesis parameters)."
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> WorkloadConfig:
        """Build from the `workload` section of a config (defaults for missing keys)."""
        if not data:
            return cls()
        default_inst = cls()
        benchmark = data.get("benchmark", default_inst.benchmark)
        generator = data.get("generator")
        jobs = data.get("jobs")
        if jobs is None:
            jobs = {} if generator else default_inst.jobs
        return cls(
            benchmark=benchmark,
            jobs=jobs,
            generator=generator,
        )


@dataclass
class SchedulingConfig:
    """Configuration for scheduling policies and circuit cutting."""

    cutting_policy: str = "greedy"  # 'greedy' or 'half'
    # Cut budget: most subexperiments per subcircuit a cut may need (6 per cut CNOT).
    # Optional cuts over budget are skipped; oversized jobs over budget are rejected.
    max_subexperiments: int = 216
    # Cut type of mandatory cuts and of algorithms that cut every circuit (cut_jobs):
    # 'gate' (two-qubit gate cuts), 'wire' (LO wire cuts) or 'auto' (qiskit-addon-cutting's
    # find_cuts over both, or the exact gate cut if cheaper). Cuts into fixed sizes
    # (Adaptive_FFD, QuFlex, SCIM_MILQ_Meta, ResourceAware) are always gate cuts.
    cut_type: str = "gate"
    # Shots of each QPD subexperiment of a cut job: 'job' runs the job's own shots, which leaves
    # the reconstruction up to A times the variance bound of the uncut circuit, A being the sum
    # of the squared QPD coefficients (1.5 per cut CNOT, 2 per cut wire, 1 + sin^2(t/2)/2 per
    # controlled phase of angle t); 'gamma' runs A times as many, which gives the uncut bound.
    cut_shots: str = "job"
    # Constructor arguments per algorithm name, e.g. {"MILQ": {"time_limit": 300}}.
    # run_pipeline passes them when the algorithm is given by name.
    algorithm_params: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cutting_policy = self.cutting_policy.lower()
        self.cut_type = self.cut_type.lower()
        if self.cut_type not in VALID_CUT_TYPES:
            raise ValueError(f"Invalid cut_type '{self.cut_type}'. Allowed: {sorted(VALID_CUT_TYPES)}")
        self.cut_shots = self.cut_shots.lower()
        if self.cut_shots not in VALID_CUT_SHOTS:
            raise ValueError(f"Invalid cut_shots '{self.cut_shots}'. Allowed: {sorted(VALID_CUT_SHOTS)}")
        if self.max_subexperiments < 1:
            raise ValueError(f"max_subexperiments must be >= 1, got {self.max_subexperiments}.")
        if self.cutting_policy not in VALID_CUTTING_POLICIES:
            raise ValueError(
                f"Invalid cutting_policy '{self.cutting_policy}'. "
                f"Allowed policies: {sorted(VALID_CUTTING_POLICIES)}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SchedulingConfig:
        """Build from the `scheduling` section of a config (defaults for missing keys)."""
        return cls(**_given(data, {
            "cutting_policy": str,
            "max_subexperiments": int,
            "cut_type": str,
            "cut_shots": str,
            "algorithm_params": _algorithm_params,
        }))


@dataclass
class ExecutionConfig:
    """Configuration for simulator execution, queue policy, and reproducibility."""

    seed: int = 0
    queue_policy: str = "strict"  # 'strict' or 'backfill'
    timeout: int = 600
    # Wait between shots, in seconds. None uses each backend's default_rep_delay
    # (250 us on the IBM fake backends), which dominates a shot's time.
    rep_delay: float | None = None
    # Fixed time every batch takes on top of its shots, in seconds (program loading, control
    # electronics). 0: a batch's time is its shots alone.
    batch_overhead: float = 0.0
    # Crosstalk error multiplier k for simultaneous neighbouring two-qubit gates
    # (pipeline/execution/crosstalk.py); 1.0 turns crosstalk off.
    crosstalk_factor: float = DEFAULT_CROSSTALK_FACTOR
    # Qiskit preset pass manager level (0-3) for every compilation: the engine's batches
    # and the algorithms' calibration estimates (circuit_composer.py::build_pass_manager)
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL

    def __post_init__(self) -> None:
        self.queue_policy = self.queue_policy.lower()
        if self.queue_policy not in VALID_QUEUE_POLICIES:
            raise ValueError(
                f"Invalid queue_policy '{self.queue_policy}'. "
                f"Allowed policies: {sorted(VALID_QUEUE_POLICIES)}"
            )
        if self.seed < 0:
            raise ValueError(f"Random seed must be a non-negative integer, got {self.seed}.")
        if self.timeout <= 0:
            raise ValueError(f"Timeout must be positive, got {self.timeout}.")
        if self.rep_delay is not None and self.rep_delay < 0:
            raise ValueError(f"rep_delay must be non-negative seconds, got {self.rep_delay}.")
        if self.batch_overhead < 0:
            raise ValueError(f"batch_overhead must be non-negative seconds, got {self.batch_overhead}.")
        if self.crosstalk_factor < 1.0:
            raise ValueError(f"crosstalk_factor must be >= 1 (1 turns crosstalk off), got {self.crosstalk_factor}.")
        if self.optimization_level not in VALID_OPTIMIZATION_LEVELS:
            raise ValueError(
                f"Invalid optimization_level {self.optimization_level}. "
                f"Allowed: {sorted(VALID_OPTIMIZATION_LEVELS)}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ExecutionConfig:
        """Build from the `execution` section of a config (defaults for missing keys)."""
        return cls(**_given(data, {
            "seed": int,
            "queue_policy": str,
            "timeout": int,
            "rep_delay": float,
            "batch_overhead": float,
            "crosstalk_factor": float,
            "optimization_level": int,
        }))


@dataclass
class BatchConfig:
    """Configuration for batch simulation runner and automated reporting."""

    algorithms: list[str] = field(default_factory=lambda: list(DEFAULT_ALGORITHMS))
    auto_compare: bool = True
    output_dir: str = "results"

    def __post_init__(self) -> None:
        if not self.algorithms:
            raise ValueError("Batch algorithms list must contain at least one algorithm.")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> BatchConfig:
        """Build from the `batch` section of a config (defaults for missing keys)."""
        return cls(**_given(data, {"algorithms": list, "auto_compare": bool, "output_dir": str}))


@dataclass
class SimulationConfig:
    """Centralized root configuration serving as Single Source of Truth (SSOT)."""

    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    machines: list[str] = field(default_factory=lambda: list(DEFAULT_MACHINES))
    scheduling: SchedulingConfig = field(default_factory=SchedulingConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)

    def __post_init__(self) -> None:
        if not self.machines:
            raise ValueError("SimulationConfig machines list must not be empty.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationConfig:
        """Create SimulationConfig from dictionary."""
        return cls(
            workload=WorkloadConfig.from_dict(data.get("workload")),
            machines=list(data.get("machines", DEFAULT_MACHINES)),
            scheduling=SchedulingConfig.from_dict(data.get("scheduling")),
            execution=ExecutionConfig.from_dict(data.get("execution")),
            batch=BatchConfig.from_dict(data.get("batch")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to nested dictionary."""
        return asdict(self)

    @classmethod
    def from_json(cls, path: Path | str) -> SimulationConfig:
        """Load configuration from JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_yaml(cls, path: Path | str) -> SimulationConfig:
        """Load configuration from YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def find_default_config(cls) -> Path | None:
        """Locate default config file in configs/default_batch.yaml."""
        if DEFAULT_CONFIG_PATH.exists():
            return DEFAULT_CONFIG_PATH
        return None

    @classmethod
    def resolve(
        cls,
        config_input: SimulationConfig | dict[str, Any] | str | Path | None = None,
    ) -> SimulationConfig:
        """Resolve and instantiate a SimulationConfig instance from diverse input types."""
        if isinstance(config_input, SimulationConfig):
            return config_input

        if isinstance(config_input, (str, Path)):
            input_path = Path(config_input)
            if not input_path.exists():
                raise FileNotFoundError(f"Configuration file not found: {input_path}")
            if input_path.suffix.lower() == ".json":
                return cls.from_json(input_path)
            return cls.from_yaml(input_path)

        if isinstance(config_input, dict):
            return cls.from_dict(config_input)

        if config_input is None:
            default_file = cls.find_default_config()
            if default_file and default_file.exists():
                return cls.from_yaml(default_file)
            return cls()

        raise TypeError(f"Unsupported configuration input type: {type(config_input)}")
