"""Central registry for quantum scheduling algorithms."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from qsched.core.job import SchedulerJobInfo
    from qsched.core.machine import MachineCharacteristic


class SchedulingAlgorithm(Protocol):
    """What the pipeline needs from an algorithm (full contract: docs/algorithms.md).

    An algorithm may also define `prepare(machines)`, run once before `execute` and
    left out of the latency (loading a trained model, for instance).
    """

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Return the jobs to run, each with assigned_machine and dispatch_order set."""
        ...


_REGISTRY: dict[str, Callable[..., SchedulingAlgorithm]] = {}


def register_algorithm[A: SchedulingAlgorithm](name: str) -> Callable[[type[A]], type[A]]:
    """Decorator to register a scheduling algorithm class under exactly one name.

    Example:
        @register_algorithm("FFD")
        class FFD:
            def execute(self, scheduler_job, machines):
                ...
    """

    def decorator(cls: type[A]) -> type[A]:
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_algorithm(name_or_instance: str | SchedulingAlgorithm, **kwargs: object) -> SchedulingAlgorithm:
    """Retrieve or instantiate an algorithm by name or instance.

    Args:
        name_or_instance: Registered algorithm name string (e.g. 'FFD', 'Adaptive_FFD',
                          'LPT', 'QGroup'), or an already instantiated algorithm object.
        **kwargs: Optional constructor arguments passed to algorithm class.

    Returns:
        Instantiated scheduling algorithm.

    Raises:
        KeyError: If algorithm name is not registered.
    """
    if not isinstance(name_or_instance, str):
        return name_or_instance

    # Importing the package registers every algorithm
    import qsched.algorithms  # noqa: F401

    if name_or_instance in _REGISTRY:
        return _REGISTRY[name_or_instance](**kwargs)

    raise KeyError(
        f"Unknown scheduling algorithm '{name_or_instance}'. "
        f"Available algorithms: {list_algorithms()}"
    )


def list_algorithms() -> list[str]:
    """Return the sorted registered algorithm names."""
    # Importing the package registers every algorithm
    import qsched.algorithms  # noqa: F401

    return sorted(_REGISTRY)
