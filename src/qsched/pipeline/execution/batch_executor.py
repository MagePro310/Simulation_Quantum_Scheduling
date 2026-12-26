"""Batch executor: execute quantum batches using True Joint Execution or standard multi-programming.

Features:
- Places each batch's qubits where the scheduling algorithm chose, or by the layout strategy
  hook if it chose nothing (defaults to Qiskit's native SabreLayout/VF2Layout).
- Clean separation between subcircuit PubResult extraction and uncut circuit baseline fidelity calculation.
- Clean presentation delegation via TimelineReporter.

A batch fails (its jobs become FAILED) only on a QiskitError: the transpiler, the circuit
library or Aer refusing the batch. Any other exception is a bug and propagates, so it
cannot pass for a failed run and leave the run's metrics computed over the jobs that
happened to survive.
"""

from collections import Counter, defaultdict
from typing import cast

from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.primitives.containers import DataBin, PrimitiveResult, PubResult
from qiskit.utils import should_run_in_parallel
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

from qsched.core.execution import (
    BatchCounts,
    BatchExecutionRecord,
    PreparedBatch,
)
from qsched.core.job import Counts, ExecutionResult, JobInfo, JobStatus, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.log import get_logger
from qsched.pipeline.execution.circuit_composer import (
    CircuitPreparation,
    InitialLayout,
    SubcircuitRegisters,
    UncutRegisters,
    compile_joint_circuits,
    merge_identical,
)
from qsched.pipeline.execution.crosstalk import apply_crosstalk, noisy_simulator
from qsched.pipeline.execution.interfaces import LayoutStrategy
from qsched.pipeline.execution.quantum_simulator import QuantumExecutor
from qsched.pipeline.execution.timeline_reporter import TimelineReporter
from qsched.utils.ideal_distribution import ideal_counts
from qsched.utils.seeding import derive_seed
from qsched.utils.timing import shots_duration

logger = get_logger(__name__)


def _sample_runs(
    simulator: AerSimulator,
    circuits: list[QuantumCircuit],
    index: list[int],
    shots: int,
    seed: int,
    *,
    fallback: AerSimulator | None = None,
) -> PrimitiveResult:
    """`shots` fresh shots for every run i of circuits[index[i]], simulating each circuit once.

    A circuit run n times is simulated with n x shots shots and each run takes its own part,
    so the runs are as independent as if each had been simulated separately.

    If Aer fails a circuit of a call (it reports "PARTIAL COMPLETED" and returns no shots
    for it, which Aer's SamplerV2 turns into a ValueError), the call is repeated with the
    same seed on `fallback`, when given. Calls that succeed never reach the fallback, so
    their samples do not depend on it.
    """
    members: defaultdict[int, list[int]] = defaultdict(list)
    for circuit, runs in sorted(Counter(index).items()):
        members[runs].append(circuit)

    sampled: dict[int, PubResult] = {}
    for runs, group in sorted(members.items()):
        # Aer's sampler, not qiskit-ibm-runtime's: the runtime one rejects the crosstalk
        # noise channels as non-ISA instructions. One call per shot count, each with its own
        # seed: the sampler reuses its seed for every shot count within a call.
        call_seed = seed if runs == 1 else derive_seed(seed, runs)
        group_circuits = [circuits[i] for i in group]
        try:
            result = AerSamplerV2.from_backend(simulator, seed=call_seed).run(group_circuits, shots=runs * shots).result()
        except ValueError as error:
            if fallback is None:
                raise
            logger.warning(
                "Aer failed %d circuit(s) of %d qubits (%s); simulating them again without gate fusion",
                len(group), max(c.num_qubits for c in group_circuits), error,
            )
            result = AerSamplerV2.from_backend(fallback, seed=call_seed).run(group_circuits, shots=runs * shots).result()
        sampled.update(zip(group, result, strict=True))

    used: Counter[int] = Counter()
    pubs = []
    for circuit in index:
        part = range(used[circuit] * shots, (used[circuit] + 1) * shots)
        used[circuit] += 1
        data = sampled[circuit].data
        pubs.append(PubResult(DataBin(**{name: bits.slice_shots(part) for name, bits in data.items()})))
    return PrimitiveResult(pubs)


class BatchExecutor:
    """Execute quantum batches on backends with True Joint Execution and count demultiplexing."""

    def __init__(
        self,
        circuit_composer: CircuitPreparation | None = None,
        quantum_runner: QuantumExecutor | None = None,
        layout_strategy: LayoutStrategy | None = None,
        reporter: TimelineReporter | None = None,
    ):
        self.circuit_composer = circuit_composer or CircuitPreparation()
        self.quantum_runner = quantum_runner or QuantumExecutor()
        self.layout_strategy = layout_strategy or LayoutStrategy()
        self.reporter = reporter or TimelineReporter()

    def execute_batch(
        self,
        now: float,
        machine: MachineCharacteristic,
        active_jobs: list[str],
        scheduler_job: dict[str, SchedulerJobInfo],
        results: dict[str, ExecutionResult],
        prepared_batch: PreparedBatch | None,
        seed: int,
        batch_id: int,
    ) -> tuple[BatchExecutionRecord, dict[str, BatchCounts] | None, str | None, PreparedBatch | None]:
        """Prepare and execute a batch on the target machine.

        Returns:
            Tuple of (batch_record, job_counts, error_message, prepared_batch_cache).
        """
        batch_record = BatchExecutionRecord(
            batch_id=batch_id,
            machine_name=machine.name,
            job_ids=tuple(active_jobs),
            shots=min(results[name].requested_shots - results[name].completed_shots for name in active_jobs),
            start_time=now,
            end_time=now,
            logical_qubits=sum(scheduler_job[name].job_info.require_circuit().num_qubits for name in active_jobs),
        )

        # Apply backend shot limit
        if max_shots := self.quantum_runner.max_shots(machine):
            batch_record.shots = min(batch_record.shots, max_shots)

        has_subexperiments = any(
            scheduler_job[name].job_info.subexperiments is not None
            for name in active_jobs
        )

        # Compile and simulate in this process. Given a list of circuits, Qiskit would fork
        # worker processes, and a fork after torch (the learned algorithms) has started
        # threads can deadlock. The transpiler seed is fixed, so the circuits are the same.
        with should_run_in_parallel.override(False):
            if has_subexperiments:
                return self._execute_joint_cutting_batch(
                    now, machine, active_jobs, scheduler_job, results, batch_record, seed, batch_id
                )
            return self._execute_standard_batch(
                now, machine, active_jobs, scheduler_job, results, prepared_batch, batch_record, seed, batch_id
            )

    def _initial_layout(
        self, machine: MachineCharacteristic, active_jobs: list[str], scheduler_job: dict[str, SchedulerJobInfo]
    ) -> InitialLayout:
        """The batch's layout: the algorithm's placement of its jobs, else the layout strategy's.

        A placement the machine cannot hold is a bug of the algorithm, so it raises ValueError
        instead of failing the batch.
        """
        infos = {name: scheduler_job[name].job_info for name in active_jobs}
        if all(scheduler_job[name].initial_layout is None for name in active_jobs):
            return self.layout_strategy.get_initial_layout(machine.quantum_machine, infos)

        physical: list[int] = []
        # The composite circuit's qubit order: cut subcircuits first (see CircuitPreparation)
        for name in sorted(active_jobs, key=lambda n: infos[n].subexperiments is None):
            layout, variants = scheduler_job[name].initial_layout, infos[name].subexperiments
            width = (variants[0] if variants else infos[name].require_circuit()).num_qubits
            if layout is None or len(layout) != width:
                raise ValueError(f"Batch {active_jobs} on {machine.name}: job {name!r} needs {width} qubits, layout {layout}.")
            physical.extend(layout)
        if len(set(physical)) < len(physical) or not set(physical) <= set(range(machine.quantum_machine.num_qubits)):
            raise ValueError(f"Batch {active_jobs} on {machine.name}: qubits {physical} overlap or do not exist.")
        return physical

    def _start_jobs(
        self,
        now: float,
        machine: MachineCharacteristic,
        active_jobs: list[str],
        results: dict[str, ExecutionResult],
        batch_record: BatchExecutionRecord,
        *,
        is_cut: bool,
    ) -> None:
        """Mark the batch's jobs RUNNING (keeping an earlier start time) and report the dispatch."""
        for name in active_jobs:
            if results[name].start_time is None:
                results[name].start_time = now
            results[name].status = JobStatus.RUNNING

        self.reporter.print_dispatch(machine.name, batch_record.job_ids, batch_record.shots, is_cut=is_cut)

    # =========================================================================
    # Branch A: True Joint Execution (with Subcircuits)
    # =========================================================================

    def _execute_joint_cutting_batch(
        self,
        now: float,
        machine: MachineCharacteristic,
        active_jobs: list[str],
        scheduler_job: dict[str, SchedulerJobInfo],
        results: dict[str, ExecutionResult],
        batch_record: BatchExecutionRecord,
        seed: int,
        batch_id: int,
    ) -> tuple[BatchExecutionRecord, dict[str, BatchCounts] | None, str | None, PreparedBatch | None]:
        """Execute batch with True Joint Execution (subexperiments composed on backend topology)."""
        self._start_jobs(now, machine, active_jobs, results, batch_record, is_cut=True)

        try:
            jobs_dict = {name: scheduler_job[name].job_info for name in active_jobs}

            # None means Qiskit's pass manager chooses the layout
            initial_layout = self._initial_layout(machine, active_jobs, scheduler_job)
            batch_seed = derive_seed(seed, batch_id)

            joint_circuits, reg_meta = self.circuit_composer.compose_joint_cutting_batch(jobs_dict)
            # Identical joint circuits are compiled and simulated once. The machine still
            # runs every one of them: time, qubit-time and gate counts below are per run.
            unique_circuits, unique_index = merge_identical(joint_circuits)
            isa_composed = compile_joint_circuits(machine, unique_circuits, seed=seed, initial_layout=initial_layout)

            # Joint circuits run one after another; each keeps only its own qubits busy
            unique_durations = [
                shots_duration(
                    c.estimate_duration(machine.quantum_machine.target, unit="s"),
                    batch_record.shots,
                    cast(float, machine.rep_delay),  # set by MachineCharacteristic.__post_init__
                )
                for c in isa_composed
            ]
            durations = [unique_durations[i] for i in unique_index]
            total_duration = sum(durations)
            qubit_time = sum(qc.num_qubits * d for qc, d in zip(joint_circuits, durations, strict=True))

            noisy_circuits = []
            runs = Counter(unique_index)
            for i, circuit in enumerate(isa_composed):
                noisy, exposed, two_qubit = apply_crosstalk(
                    circuit, machine.quantum_machine, machine.crosstalk_factor
                )
                noisy_circuits.append(noisy)
                batch_record.crosstalk_exposed_gates += exposed * runs[i]
                batch_record.two_qubit_gates += two_qubit * runs[i]

            backend = machine.quantum_machine
            raw_res = _sample_runs(
                noisy_simulator(backend), noisy_circuits, unique_index, batch_record.shots, batch_seed,
                fallback=noisy_simulator(backend, fusion=False),
            )

            # Demultiplex results for each active job
            job_counts: dict[str, BatchCounts] = {}
            for name in active_jobs:
                meta = reg_meta[name]
                if isinstance(meta, SubcircuitRegisters):
                    job_counts[name] = self._extract_subcircuit_results(raw_res, meta)
                else:
                    info = scheduler_job[name].job_info
                    job_counts[name] = self._extract_uncut_results(raw_res, meta, info, batch_record.shots, batch_seed)

            elapsed = max(total_duration, 0.0001)
            # One overhead for the batch, however many joint circuits it runs
            batch_record.end_time = now + machine.batch_overhead + elapsed
            # Keep qubit-time consistent with the minimum duration a batch is given
            batch_record.qubit_time = (
                qubit_time * elapsed / total_duration if total_duration > 0
                else batch_record.logical_qubits * elapsed
            )
            return batch_record, job_counts, None, None

        except QiskitError as e:
            return batch_record, None, f"Batch {batch_id} execution failed: {e}", None

    @staticmethod
    def _extract_subcircuit_results(raw_res: PrimitiveResult, meta: SubcircuitRegisters) -> BatchCounts:
        """Extract measurement results and wrap DataBin / PubResult for cut subcircuits.

        The QPD result is returned in BatchCounts.sub_result rather than written to the
        cutting context: a subcircuit can run over several batches or several shot
        shards, and ReconstructionHandler merges those before reconstruction.
        """
        pubs = []
        for p in raw_res[: meta.num_variants]:
            obs_data = getattr(p.data, meta.obs)
            qpd_name = meta.qpd
            if qpd_name and hasattr(p.data, qpd_name):
                qpd_data = getattr(p.data, qpd_name)
                db = DataBin(observable_measurements=obs_data, qpd_measurements=qpd_data)
            else:
                db = DataBin(observable_measurements=obs_data)
            pubs.append(PubResult(db))

        sub_res = PrimitiveResult(pubs)

        first_counts = dict(sub_res[0].data.observable_measurements.get_counts())

        return BatchCounts(
            distribution_no_noise=first_counts,
            distribution_with_noise=first_counts,
            sub_result=sub_res,
        )

    @staticmethod
    def _extract_uncut_results(
        raw_res: PrimitiveResult, meta: UncutRegisters, info: JobInfo, shots: int, seed: int
    ) -> BatchCounts:
        """Extract noisy counts and attach the exact ideal reference for an uncut circuit.

        `seed` is the batch's own seed; it is used only if the ideal reference has to
        fall back to sampling (see utils/ideal_distribution.py).
        """
        raw_pub = raw_res[0]
        counts_with_noise = dict(getattr(raw_pub.data, meta.meas).get_counts())

        return BatchCounts(
            distribution_no_noise=ideal_counts(info.circuit, shots, seed=seed),
            distribution_with_noise=counts_with_noise,
        )

    # =========================================================================
    # Branch B: Standard Multi-Programming Composite Batch
    # =========================================================================

    def _execute_standard_batch(
        self,
        now: float,
        machine: MachineCharacteristic,
        active_jobs: list[str],
        scheduler_job: dict[str, SchedulerJobInfo],
        results: dict[str, ExecutionResult],
        prepared_batch: PreparedBatch | None,
        batch_record: BatchExecutionRecord,
        seed: int,
        batch_id: int,
    ) -> tuple[BatchExecutionRecord, dict[str, BatchCounts] | None, str | None, PreparedBatch | None]:
        """Execute standard multi-programming composite batch."""
        if prepared_batch is None or prepared_batch.job_ids != batch_record.job_ids:
            try:
                jobs_dict = {name: scheduler_job[name].job_info for name in active_jobs}
                prepared_batch = self.circuit_composer.prepare_batch(
                    machine,
                    jobs_dict,
                    seed=seed,
                    initial_layout=self._initial_layout(machine, active_jobs, scheduler_job),
                )
            except QiskitError as e:
                return batch_record, None, f"Batch {batch_id} preparation failed: {e}", None

        duration = shots_duration(prepared_batch.duration_per_shot, batch_record.shots, cast(float, machine.rep_delay))
        batch_record.end_time = now + machine.batch_overhead + duration
        if machine.batch_overhead:  # no qubit works during it
            batch_record.qubit_time = batch_record.logical_qubits * duration

        self._start_jobs(now, machine, active_jobs, results, batch_record, is_cut=False)

        try:
            merged_counts = self.quantum_runner.execute_batch(
                machine,
                prepared_batch,
                batch_record.shots,
                seed=derive_seed(seed, batch_id),
            )
            batch_record.crosstalk_exposed_gates = merged_counts.crosstalk_exposed_gates
            batch_record.two_qubit_gates = merged_counts.two_qubit_gates
            job_counts = self.split_counts(prepared_batch, merged_counts)
            for name, counts in job_counts.items():
                counts.distribution_no_noise = ideal_counts(
                    scheduler_job[name].job_info.circuit,
                    batch_record.shots,
                    seed=derive_seed(seed, batch_id, name),
                )
            return batch_record, job_counts, None, prepared_batch
        except QiskitError as e:
            return batch_record, None, f"Batch {batch_id} execution failed: {e}", prepared_batch

    @staticmethod
    def split_counts(prepared_batch: PreparedBatch, merged_counts: BatchCounts) -> dict[str, BatchCounts]:
        """Split merged batch results into individual job counts.

        Each job's keys follow Qiskit's convention over its own classical bits (its
        clbit 0 rightmost), the same as the joint path and the exact ideal reference,
        so counts from batches on either path add up correctly.
        """
        job_counts = {}

        for job_id in prepared_batch.job_ids:
            bit_indices = tuple(reversed(prepared_batch.classical_bits[job_id]))
            no_noise: Counts = {}
            with_noise: Counts = {}

            for bitstring, count in merged_counts.distribution_no_noise.items():
                job_bits = "".join(bitstring[-(i + 1)] for i in bit_indices)
                no_noise[job_bits] = no_noise.get(job_bits, 0) + count

            for bitstring, count in merged_counts.distribution_with_noise.items():
                job_bits = "".join(bitstring[-(i + 1)] for i in bit_indices)
                with_noise[job_bits] = with_noise.get(job_bits, 0) + count

            job_counts[job_id] = BatchCounts(
                distribution_no_noise=no_noise,
                distribution_with_noise=with_noise,
            )

        return job_counts
