"""Central registry for quantum scheduling algorithms."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from qsched.algorithms import ALGORITHM_MODULES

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

    module = ALGORITHM_MODULES.get(name_or_instance)
    if name_or_instance not in _REGISTRY and module is not None:
        # Importing the module registers the algorithm. This runs before the schedule
        # phase starts timing, so the import never counts in schedule_latency.
        importlib.import_module(module)

    if name_or_instance in _REGISTRY:
        return _REGISTRY[name_or_instance](**kwargs)

    raise KeyError(
        f"Unknown scheduling algorithm '{name_or_instance}'. "
        f"Available algorithms: {list_algorithms()}"
    )


def list_algorithms() -> list[str]:
    """Return the sorted algorithm names: the built-in ones and any registered since."""
    return sorted(set(ALGORITHM_MODULES) | set(_REGISTRY))


def import_all_algorithms() -> None:
    """Import every built-in algorithm module, registering all of them."""
    for module in sorted(set(ALGORITHM_MODULES.values())):
        importlib.import_module(module)
