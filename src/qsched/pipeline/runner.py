"""The single path through the simulator: config -> input -> schedule -> execution -> results.

Both CLIs (qsched-run, qsched-batch) and the experiment runner call `run_pipeline`.
Read it top to bottom to follow one simulation:

    1. InputPhase      builds the circuits and machines the config describes
    2. SchedulePhase   cuts circuits too large for any machine, then runs the algorithm
    3. ExecutionPhase  simulates the schedule on a virtual clock and computes the metrics
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qsched.algorithms.registry import SchedulingAlgorithm, get_algorithm
from qsched.core.schedule_result import ResultOfSchedule
from qsched.core.simulation_config import SimulationConfig
from qsched.log import get_logger
from qsched.pipeline.execution.orchestrator import ExecutionPhase
from qsched.pipeline.input.input_phase import InputPhase
from qsched.pipeline.schedule.schedule_phase import SchedulePhase
from qsched.utils.provenance import git_commit, workload_fingerprint
from qsched.utils.serialization import print_schedule_result, serialize_result

logger = get_logger(__name__)


def run_pipeline(
    algorithm: str | type[SchedulingAlgorithm] | SchedulingAlgorithm,
    config: SimulationConfig | dict[str, Any] | str | Path | None = None,
    json_output: Path | str | None = None,
    gantt_output_path: str | Path | None = None,
    *,
    draw_gantt: bool = True,
) -> dict[str, Any]:
    """Simulate one scheduling algorithm on the workload and machines of `config`.

    Every parameter of the run comes from the config (SimulationConfig is the single
    source of truth); the arguments here only choose the algorithm and where outputs go.

    Args:
        algorithm: A registered name (e.g. 'FFD'), an algorithm class, or an instance.
            A name is built with `scheduling.algorithm_params.<name>` from the config.
        config: SimulationConfig, dict, or path to a YAML/JSON file
            (None: configs/default_batch.yaml).
        json_output: Where to write the serialized result, if anywhere.
        gantt_output_path: Where to save the Gantt chart (default: results/charts/).
        draw_gantt: False skips the chart (it can be redrawn from the JSON's batches);
            drawing it takes about 10% of a run.

    Returns:
        The serialized result (the same dict that is written to `json_output`).
    """
    config = SimulationConfig.resolve(config)
    algorithm = _instantiate(algorithm, config)
    capture = ResultOfSchedule()  # each phase records its metadata here

    # 1. Input: circuits and machines
    jobs, machines = InputPhase(config=config).create_input(capture)
    capture.workload_fingerprint = workload_fingerprint(jobs, config.workload.benchmark, machines)
    capture.git_commit = git_commit()
    capture.config = config.to_dict()

    # 2. Schedule: mandatory cuts, then the algorithm's machine and order decisions
    schedule_phase = SchedulePhase(
        algorithm=algorithm,
        cutting_policy=config.scheduling.cutting_policy,
        max_subexperiments=config.scheduling.max_subexperiments,
        cut_type=config.scheduling.cut_type,
        cut_shots=config.scheduling.cut_shots,
    )
    schedule = schedule_phase.execute(jobs, machines, capture)

    # 3. Execution: discrete-event simulation, batches on Aer, reconstruction, metrics
    ExecutionPhase().execute(
        machines,
        schedule,
        queue_policy=config.execution.queue_policy,
        seed=config.execution.seed,
        gantt_output_path=str(gantt_output_path) if gantt_output_path else None,
        draw_gantt=draw_gantt,
        capture_result_schedule=capture,
        rejected_jobs=schedule_phase.rejected,
    )

    # 4. Report
    print_schedule_result(capture)
    result_data = serialize_result(capture)
    if json_output:
        Path(json_output).write_text(json.dumps(result_data, indent=2), encoding="utf-8")
        logger.info("\nJSON output written to: %s", json_output)
    return result_data


def _instantiate(
    algorithm: str | type[SchedulingAlgorithm] | SchedulingAlgorithm, config: SimulationConfig
) -> SchedulingAlgorithm:
    """Turn a registered name or a class into an algorithm instance; pass instances through."""
    if isinstance(algorithm, str):
        params = config.scheduling.algorithm_params.get(algorithm, {})
        return get_algorithm(algorithm, **params)
    if isinstance(algorithm, type):
        return algorithm()
    return algorithm
