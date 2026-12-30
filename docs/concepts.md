# Concepts

The terms the code and the other docs use without explaining them. Read this first if
quantum computing or scheduling is new to you; [architecture.md](architecture.md) then
shows how the simulator implements each idea.

## The problem in one paragraph

Users submit quantum circuits (*jobs*), each to be run a number of times (*shots*). A
cluster of quantum computers (*QPUs*, here simulated IBM devices) runs them. A
*scheduling algorithm* decides which QPU runs each job and in what order. It may run several
small jobs on one QPU at the same time (*multi-programming*), cut a large circuit into
smaller pieces (*circuit cutting*), or split a job's shots across QPUs (*shot
distribution*). The simulator executes the resulting schedule and measures how long it
took (*makespan*) and how accurate the results were (*fidelity*), so algorithms can be
compared on identical workloads.

## Hardware and jobs

| Term | Meaning |
| --- | --- |
| **QPU / machine / backend** | One quantum processor. Here an IBM *fake backend* (`FakeBelemV2`, ...): a real device's qubit layout, gate times and calibrated error rates, simulated with Qiskit Aer. Its **capacity** is its number of qubits. In code a `MachineCharacteristic`, keyed by the backend's name (`fake_belem`). |
| **Job / circuit** | One quantum circuit to run (a `JobInfo`). Its **width** is its number of qubits. Circuits come from MQT Bench (`ghz`, `dj`, `qftentangled`, `grover`, ...). |
| **Shots** | How many times a circuit is run. Each run gives one bitstring, so the result is a histogram (**counts**) of bitstrings. |
| **Transpilation / compilation** | Rewriting a circuit into the gates and qubit connections a device supports. The compiled circuit's **duration** comes from the device's gate times. |
| **Calibration** | The device's measured error rate of each gate and readout. Many algorithms estimate a job's **success probability** (also ESP) as the product of `(1 - error)` over its compiled gates. **EPST** (estimated probability of a successful trial, from QuCloud+) is the same estimate for a job compiled together with the jobs it shares the QPU with; QGroup and QuFlex use it. |
| **rep_delay** | The wait between two shots on a device (250 µs on IBM fake backends). For a small circuit it is longer than the circuit itself, so it dominates run time. |
| **Crosstalk** | Extra error when two-qubit gates run at the same time on neighbouring qubits. The simulator adds it for every such pair (`execution.crosstalk_factor`). |

## Scheduling

| Term | Meaning |
| --- | --- |
| **Schedule** | For every job: its machine (`assigned_machine`), its place in that machine's queue (`dispatch_order`) and the jobs it must wait for (`depends_on`). In code a `SchedulerJobInfo`. |
| **Layout / qubit placement** | Which physical qubit each qubit of a job starts on (`initial_layout`). Part of the schedule for the algorithms whose papers choose it (`NoTaDS`, `QOS`, `ResourceAware`, `MTMB`, `QuCloudPlus`); Qiskit chooses it for the others. |
| **Multi-programming / co-location** | Running several jobs on one QPU at once, on disjoint qubits, as one combined circuit. Uses idle qubits, but jobs can disturb each other (crosstalk, worse qubits). |
| **Batch** | The set of jobs a QPU runs together at one time. A batch lasts as long as the combined circuit takes for its shots. |
| **Virtual time** | Simulated device time, not wall-clock time. Batches start and end on a virtual clock; the Aer simulation that produces their counts takes however long it takes. |
| **Makespan** | Virtual time from the start until the last job finishes. Lower is better. |
| **Turnaround / waiting time** | Per job: finish time minus arrival time, and that minus the time it actually ran. |
| **Utilization** | Qubit-seconds used by batches over capacity × makespan: how much of the cluster was busy. |
| **Fidelity** | How close a job's noisy counts are to the exact ideal distribution (Hellinger fidelity, 1 = identical). Reported as a mean weighted by circuit width. |
| **Schedule latency / setup time** | Wall-clock time the algorithm took to decide (`schedule_latency`), and to load what it needs beforehand, such as a trained model (`setup_time`). |

## Circuit cutting

| Term | Meaning |
| --- | --- |
| **Circuit cutting** | Splitting a circuit into smaller **subcircuits** (also *fragments* or *pieces*) that each fit a smaller QPU, running them separately and combining their results classically (**reconstruction**). |
| **Gate cut / wire cut** | Where the circuit is cut: through a two-qubit gate (the default), or along a qubit's timeline (a wire cut, which adds one qubit to a piece). |
| **QPD** | Quasi-probability decomposition: the maths that makes cutting exact. A cut gate is replaced by several simpler operations, each run as its own circuit and combined with positive and negative weights. |
| **Subexperiments** | The circuit variants QPD creates for a subcircuit. Each cut CNOT gives 6, so `k` cuts give 6^k variants, each run for the full shot count. The default budget is 216 = 6^3, 3 cut CNOTs (`scheduling.max_subexperiments`; [why](algorithms.md)). |
| **Sampling overhead** | How many more shots a cut circuit needs to reach the same accuracy: 9 per cut CNOT, so 9^k. This is the "cutting overhead" in the results. |
| **LO / LOCC** | Local operations (LO): the pieces run independently. LOCC (with classical communication between pieces) is cheaper but not supported here. |
| **Mandatory / optional cut** | A circuit wider than every QPU must be cut before scheduling (`PreSchedulePhase`; policy `greedy` or `half`). An algorithm may also cut circuits that would fit, to fill idle qubits (optional cut). |
| **Shot distribution / shards** | Running a job's shots on several QPUs: the job is replaced by **shards**, each with part of the shots, whose counts are merged afterwards. Done after cutting, never before. |

## Algorithm families

| Term | Meaning |
| --- | --- |
| **Bin packing (FFD)** | Treat each QPU as a bin of `capacity` qubits and pack jobs into bins, largest first. The repository's own heuristics (`FFD`, `FFD_v2`, `Adaptive_FFD`; analysis group `ours`) work this way. |
| **MILP / ILP** | Mixed-integer (linear) programming: the schedule is written as an optimisation problem and solved exactly or within a time limit (`MILQ`, `QGroup`, `NoTaDS`). |
| **NSGA-II / III** | Evolutionary multi-objective search that returns a set of trade-offs (a Pareto front) between, for example, completion time and error (`QCOEM`, `Qonductor`). |
| **RL / GNN** | A reinforcement learning agent (`SCIM_MILQ_RL`) and a graph neural network fidelity predictor (`FidelityGNN`), trained ahead of time; their weights are in `checkpoints/`. |
| **Baseline policies** | Simple rules the papers compare against (`Greedy`, `RoundRobin`, `BestFidelity`, ...; analysis group `baseline_policies`), kept so each paper's claim can be checked against its own baseline. |
