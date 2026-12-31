# Scheduling algorithms

Every algorithm the simulator ships, grouped by role, with the modelling choices made where its paper leaves something open. The developer template is in [`src/qsched/algorithms/README.md`](../src/qsched/algorithms/README.md); the analysis groups (`ours`, `baseline_policies`, `reimplemented`, and the overlapping `ours_vs_reimplemented`) are defined in [`experiments/analysis.yaml`](../experiments/analysis.yaml).

> Paths such as `pipeline/execution/orchestrator.py` are relative to `src/qsched/`;
> paths that start with a top-level directory (`configs/`, `experiments/`, `checkpoints/`) are relative to the repository root.

## Algorithm contract

An algorithm is a class decorated with `@register_algorithm("Name")` (one exact, case-sensitive name; there are no aliases) whose `execute(scheduler_job, machines)` returns a `dict[str, SchedulerJobInfo]`; `machines` is a `dict[str, MachineCharacteristic]`. The engine never calls `execute` with no jobs (`SchedulePhase` passes an empty batch through), so an algorithm may assume at least one. The pipeline types an algorithm as the `SchedulingAlgorithm` Protocol (`algorithms/registry.py`), which any class with that `execute` satisfies. See `src/qsched/algorithms/README.md` for a template. The rules that aren't obvious:

- **Add its name and module to `ALGORITHM_MODULES` in `src/qsched/algorithms/__init__.py`.** Registration happens when the module is imported; `get_algorithm(name)` imports only that algorithm's module (before the schedule phase starts timing), so a run doesn't load the other algorithms' dependencies, and an algorithm missing from the map doesn't exist. `tests/algorithms/test_algorithm_registry.py` checks the map against what the modules register.
- **Set `assigned_machine` on every returned job.** An unassigned job never enters a queue, and the run ends with `RuntimeError: Cannot make progress`. Set `dispatch_order` too; it sorts each machine's queue.
- **Return the dict the engine should run.** Algorithms that cut circuits replace parents with children in the returned dict, so the return value is not necessarily the input.
- **Cut with `SchedulingCutterHelper`**, as described below.
- **Set `initial_layout` only if the algorithm places qubits itself**, as described in "Qubit placement" below: the physical qubit where each qubit of the job's circuit starts. Leave it None otherwise, and Qiskit places the batch. The jobs of one batch either all have one, on different qubits, or none has; anything else raises `ValueError` when the batch starts.

### Qubit placement

Which physical qubits a job gets decides its SWAPs and its noise, and two jobs that share a
machine need qubits of their own, so on quantum machines placement is part of the schedule.
An algorithm places its jobs' qubits here exactly when its paper does; the others leave them to
Qiskit, as their papers do. The helpers are in `algorithms/placement.py`; both estimate a
placement on the job compiled with it.

| Algorithm | How its paper places qubits | Helper |
| --- | --- | --- |
| `NoTaDS` | each job on mapomatic's least noisy layout, whose score is the ILP's cost | `best_placement` |
| `QOS` | the estimator's mapomatic layouts; two bundled jobs keep a free qubit between them | `best_placement`, then `region_placements` for a pair whose layouts are too close |
| `ResourceAware` | jobs that share a QPU take disjoint connected regions | `region_placements` |
| `MTMB` | each circuit on the free region with the highest weighted gate and readout fidelity, the main circuit first; the qubits next to a placed circuit are closed to the others | `Device.regions`, ranked by its own score, then `region_layout` |
| `QuCloudPlus` | community-detection partition, then degree-aware allocation | `baselines/qucloud_mapping.py` |

- These five take `qubit_placement=False` (`algorithm_params`) to leave placement to Qiskit and
  keep everything else: comparing the two says what choosing the qubits is worth.
- The gain depends on the transpiler level. At level 1, the default, Qiskit keeps the trivial
  layout (qubits 0, 1, ...) whenever it needs no SWAP, whatever the noise, which is the case of
  most 2- and 3-qubit circuits: on Vigo a 2-qubit GHZ has an estimated fidelity of 0.893 there and
  0.957 on the best qubits. Levels 2 and 3 look for the least noisy layout themselves and find
  the same 0.957. Suite `placement` of `experiments/generate.yaml` measures the gain at both, for
  all but `MTMB`, which was added after it.
- **Buffers and topology.** On the five-qubit T-shaped machines (Belem, Lima, Ourense, Quito,
  Valencia, Vigo) no two connected regions of two or more qubits have a free qubit between
  them, so there `QOS` and `MTMB` put two circuits together only if one is a one-qubit subcircuit.
  The linear ones hold 2 + 2, the 7- and 27-qubit ones more. `MTMB` reaches 2 + 2 on Manila and
  Santiago only: its main circuit takes the best region, which on Bogota and Rome is a pair in the
  middle of the line and shuts out every other pair.
- On the 7-qubit H-shaped machines no three links are disjoint, so `ResourceAware` puts at most
  two jobs of two or more qubits there, although seven qubits would hold three.
- The placement fixes where the qubits start. Routing is the engine's: a deep circuit compiled
  again with the same start can get other SWAPs than the ones it was scored with.

### Circuit cutting from an algorithm

`SchedulingCutterHelper` (`pipeline/schedule/cutting/schedule_cutter_helper.py`) is the one
entry point for cutting.

**Which jobs can be cut.** `can_cut` only accepts root circuits, so subcircuits are never
re-cut.

**Sizes and placement.** Callers fix the subcircuit *sizes*; `cut_placement.py::plan_cut`
picks *which qubits* go where to minimise the sampling overhead:

- exact enumeration up to 2·10^5 assignments, else pairwise-swap local search;
- ties go to the contiguous assignment, so GHZ cuts as before;
- `estimate_cut` costs a cut without generating it.

**Budget.** `cut_job` raises `CutBudgetExceeded` when the cheapest cut needs more than
`max_subexperiments` (`scheduling.max_subexperiments`, default 216 = 6^3) subexperiments per
subcircuit; `cut_jobs` then leaves the job whole. The parent's `cutting_context.num_cuts` /
`num_wire_cuts` record the cut.

The budget is the environment's capacity, the same for every algorithm, and is set by the number
of CNOTs a cut may go through (qiskit-addon-cutting gives 6 subexperiments per CNOT). An
algorithm that weighs the cost of cutting does so on its own, below the budget. The experiments use
the default, and the larger one in a sweep of its own (`cut_budget` in `experiments/generate.yaml`):

| Cut CNOTs | Budget | Where | Why |
| --- | --- | --- | --- |
| 3 | 6^3 = 216 (default) | everywhere | The smallest budget under which every circuit of the experiments that is wider than the largest machine still runs: DJ with 6-7 qubits (`half`) on the 5-qubit clusters and DJ with 10 qubits (`greedy`) on the cluster whose largest machine has 7 all cut 3 CNOTs (`experiments/dataset/DATASET.md` lists the cheapest greedy cuts) |
| 4 | 6^4 = 1296 | `mixed` x grover | One CNOT more: also allows costlier optional cuts (3-qubit Grover), which shows the algorithms that ignore the cost of cutting. The cuts of the other families stay the same |

**Cut types** (`scheduling.cut_type`, default `gate`):

| `cut_type` | What it cuts |
| --- | --- |
| `gate` | two-qubit gates (QPD, LO): overhead 9 and 6 subexperiments per CNOT |
| `wire` | LO wire cuts: overhead 16 and 8 subexperiments per wire; never falls back to gate cuts |
| `auto` | qiskit-addon-cutting's `find_cuts` over LO gate and wire cuts, or the exact gate cut if cheaper (`cutter_pipeline.py::plan_to_fit`) |

- Wire cutting has no classical communication between pieces (LOCC is not supported), so
  it is the costlier option and `auto` picks gate cuts on every benchmark family.
- A wire cut adds a qubit, so it can't give caller-fixed sizes. `cut_type` therefore only
  applies where every piece just has to fit a width: `cut_to_fit` (PreSchedule's mandatory
  cut) and `cut_jobs` (FFD_v2, CutAndShoot, NoTaDS). `cut_job` / `estimate_cut`
  (Adaptive_FFD, QuFlex, SCIM_MILQ_Meta, ResourceAware) always cut gates.
- `find_cuts`' result is checked: a piece wider than asked, or a library error (it fails on
  Grover), means no wire cut.
- All wire cuts go through `cutter_pipeline.py::cut_wires`, a copy of the library's with the
  per-qubit cut count fixed. qiskit-addon-cutting 0.10 counts with `groupby` on an unsorted
  list, so cuts on one wire that aren't adjacent in the circuit get too few qubits (a wrong
  circuit or `Index out of range`). Don't call the library's `cut_wires` directly.

---

## Ours (`algorithms/baselines/`)

This repository's own heuristics (analysis group `ours`).

### `FFD`
- **Module**: `algorithms/baselines/ffd.py`
- **Core idea**: First Fit Decreasing bin packing by qubit width; packs multiple circuits onto one QPU per round.
- **Notes**: Ignores arrival time and priority.

### `FFD_v2`
- **Module**: `algorithms/baselines/ffd_v2.py`
- **Core idea**: Cuts every eligible root circuit up front via `cut_jobs` (respecting `scheduling.cut_type` and `max_subexperiments`), then runs `FFD`.

### `Adaptive_FFD`
- **Module**: `algorithms/baselines/adaptive_ffd.py`
- **Core idea**: Packs circuits uncut when they fit; only cuts a circuit into `[slack, remainder]` when doing so fills an open bin's slack.
- **Parameters**: `max_overhead_threshold` (default `81.0`) gates whether a candidate gate cut is committed.

### `LPT`
- **Module**: `algorithms/baselines/lpt.py`
- **Core idea**: Longest job first onto the machine that finishes earliest.
- **Notes**: Each job depends on the previous one on its machine (`P||Cmax`: one job at a time), so `LPT` never multi-programs; deliberate, as it serves as the no-multiprogramming baseline.

---

## Reimplemented papers: Batch and Window Cluster Schedulers

Papers that schedule a batch of jobs across a cluster of independent QPUs, the problem this simulator studies (analysis group `reimplemented`). Most take the whole batch at once; `QuFlex`, `SCIM_MILQ_*`, `QCOEM`, `Qonductor`, `QOS`, `MTMB` and `QCRAFT_Shotwise` schedule a window or round of waiting jobs, which here is the batch. `MTMB` and `QCRAFT_Shotwise` joined after the predictions had been tested, so no prediction covers them (`experiments/README.md`, "The algorithms"). Two papers, Cut&Shoot and FitCut, schedule only the pieces (or shot shares) of **one** circuit at a time: running `CutAndShoot` and `FitCut` on a batch is this repository's extension, not the papers' setting, so the experiments left both out on 2026-12-31 (`experiments/README.md`, "The algorithms"); their code stays registered (`NoTaDS` also reports one circuit at a time, but states its problem for a list of circuits). A paper that places each job alone as it arrives, without ever comparing waiting jobs, is out of scope.

### `QGroup`
- **Module**: `algorithms/optimizers/qgroup.py` — Orenstein & Chaudhary, QCE 2024
- **Core idea**: Dynamic-programming job grouping combined with a BILP/MILP (`scipy.optimize.milp`) over execution workloads (`X`). One batch runs per workload; jobs spanning multiple workloads are split into shot shards.
- **Parameters & Estimates**: Per-shot runtime = sum of calibrated gate durations of the compiled job (`× r` for a cut subcircuit); EPST = product of `1 - error` over the job's compiled gates and measurements, on the qubits assigned inside its workload; `m = 0.748`, `d = 1.8 s`, `time_limit = 30 s`.
- **Paper differences**: Uses `eta = 1.0` instead of the paper's `0.75` (5-qubit devices), and omits the paper's 50-job scheduling window. The paper takes QuCloud+'s EPST, which raises the average reliability (`1 - error`) of the job's physical qubits to its gate and qubit counts (Eq. 5 of arXiv:2207.14483v1); here it uses the error of each compiled gate, as in `QuCloudPlus` and `QuFlex`. Neither form has a crosstalk term. If the BINLP hits `time_limit`, keeps its best feasible schedule or falls back to `FastSchedule`.

### `QuFlex`
- **Module**: `algorithms/optimizers/quflex.py` — Kulkarni et al., SCI 2025 (DOI `10.1109/SCI68648.2025.11333863`, no reference code)
- **Core idea**: Extends `QGroup` with iterative adaptive gate cutting (Alg. 1) and Eq. 6 DP grouping (Alg. 2). Builds a schedule, then cuts the first job (machine by machine, group by group) whose cheapest within-budget two-way cut `[a, n-a]` fits `N_slots = sum_groups floor((Q_m - sum_q) / Q_max_sub)` (Eqs. 7–8), repeating until no job is cut.
- **Parameters & Estimates**: Grouping uses Eq. 6 (`inf` if `sum_q > Q`, else `max T / min T - 1`; `Q` = largest machine; `alpha` per singleton kept), selecting the `(group, machine)` minimising `finish + QGroup MILP makespan - ln(min EPST)`.
- **Paper differences**: Keeps a cut only if `engine_makespan` drops (using `estimators.processing_time` per batch; `require_improvement=False` follows the paper listing). Because `QGroup`'s `d = 1.8 s` outweighs gate-only shot times and ignores subexperiment overhead, rejected cuts restore the parent fields; subcircuits keep the parent's shots.

### `MILQ`
- **Module**: `algorithms/optimizers/milq.py` — Seitz et al., arXiv:2311.17490 (prototype `github.com/qc-tum/milq`, "simple" model)
- **Core idea**: Time-indexed MILP minimising makespan solved by HiGHS (`highspy`), warm-started from a greedy serial schedule. Jobs starting at the same timestep on a machine form one batch; batches execute behind a barrier.
- **Parameters & Estimates**: `p_jm = estimators.processing_time` (engine's `shots * (transpiled duration + rep_delay) * subexperiments`); `T = 16` timesteps (instead of prototype's `128`, where HiGHS fails to improve on the warm start); `time_limit = 300 s`.
- **Paper differences**: Setup times are `0` (no reconfiguration cost in the simulator, so the paper's "extended" model shares the same optimum).

### `SCIM_MILQ_Meta`
- **Module**: `algorithms/optimizers/scim_milq_meta.py` — Seitz, Geiger, Mendl et al., QCE 2024 (`arXiv:2404.03512`, prototype `github.com/qc-tum/milq` branch `classical-scheduling`)
- **Core idea**: Scatter search over ordered per-machine timeslots (each timeslot = one batch). Initialises an FFD population across 5 cut schemes (`greedy`, `even`, `random`, `choice`, `fixed=10`), then iterates `N = 100` rounds of within/between-machine swaps, worst-to-best timeslot improvement, and elite + diversity selection (`k = 10` each, Eq. 10).
- **Parameters & Estimates**: Cost Eq. 7 (`max` over a machine's jobs of `completion * priority`, `alpha = 1`, `l(m) = 0`, no preference term; `aggregation="sum"` selects the prototype's sum). Planned cuts are costed via `estimate_cut` and generated only for the best schedule; cuts over `max_subexperiments` leave the job whole.
- **Paper differences**: Prototype's informed/resource-optimal schemes duplicate `greedy` after `PreSchedulePhase` and are omitted; swapping whole timeslots (`randint(1)` in prototype) never triggers and is omitted; improvement moves one timeslot to the single best machine as written in the paper rather than duplicating across all machines.

### `SCIM_MILQ_RL`
- **Module**: `algorithms/learned/scim_milq_rl.py` (env in `algorithms/learned/ml/scim_env.py`) — Seitz et al., QCE 2024, Sec. V-B
- **Core idea**: Subclass of `SCIM_MILQ_Meta` whose trained SB3 PPO agent edits an initial uncut FFD timeslot schedule via `(Cut, Move, Swap, Terminate)` actions.
- **Parameters & Model**: Observation `(P_max, sum f_i)` where `f_i = max_m (1 - success_probability)` scaled by `depth_ratio` (Eq. 4); rollout ≤ `1000` steps, falling back to the last feasible state if needed. Reward (`reward`, training only): `"improvement"` (default, ours) pays `(C_ref before - C_ref after) / C_0` per step, `C = 0.5 * P_max + 5 * sum f` of the latest feasible schedule, `-0.01` per invalid action; `"cost"` is the paper's `-(0.5 * P_max + 5 * sum f)` every step (Eq. 11, `× 5` on invalid action, `-1e9` on infeasible terminate).
- **Why not Eq. 11**: it charges the whole schedule's cost at every step, so terminating at once is the optimal policy (on all 20 validation workloads it returns more than any feasible single Move followed by Terminate; the best such Move saves at most 7.8% of the cost, seed 20007: -6.9 against -12.7). The policy trained on it (`checkpoints/SCIM_MILQ_RL/paper_reward/`, 1M steps) terminates at step 1 and returns the FFD start. In 18 of its 22 validation rollouts it does so on every workload; in the other 4 (200k-350k steps) it repeats an invalid action for 1000 steps on one workload, which also leaves the FFD start unchanged. The prototype computes the same reward.
- **Action masks**: sb3-contrib's `MaskablePPO` samples through `ScimSchedulingEnv.action_masks` (current jobs, timeslots and cut sizes), as the prototype samples its Dict action through masks. Unmasked, the `MultiDiscrete([4, 128, 128, 1024])` space made almost every exploratory edit invalid (a random Move is valid about 0.15% of the time on 8 jobs and 3 machines), and with `"improvement"` alone the policy still terminated at step 1. A plain PPO checkpoint (`paper_reward/`) still loads and runs unmasked.
- **Checkpoint & Training**: Trained via `experiments/train/scim_milq_rl.py` (`--reward`; 1M steps, best checkpoint at 250k). Over the 20 validation workloads the policy lowers P_max to 0.976 of the FFD start on average (SCIM_MILQ_Meta: 0.907), from 2 workloads (0.588, 0.924); on 14 it still terminates at once, on 4 it edits for 1000 steps without gain. The paper's observation `(P_max, sum f)` carries nothing about which job to move, which limits what any policy can learn here.

### `QCOEM`
- **Module**: `algorithms/optimizers/qcoem.py` — Pham et al., arXiv:2607.25358
- **Core idea**: Multi-objective NSGA-II (default) or NSGA-III over a node-index vector, selecting a compromise solution via AASF over the min-max normalised Pareto front. Runs one task at a time per QPU (no multi-programming), FIFO in input order.
- **Parameters & Objectives**: `f1` mean node completion time (`t_exec = critical-path gate time * shots`, no readout or `rep_delay` per Eq. 1), `f2` mean error (`1 - prod(1 - eps)` including readout), `f3` population std of node loads. Pop `300`, ≤ `1000` generations, two-point crossover `0.9`, AASF `rho = 1e-4`, Balanced weights `[0.35, 0.45, 0.20]`.
- **Paper differences**: Eq. 13 divides by weight `w` (making larger weights matter *less*), implemented as printed; the whole batch runs as one round with `H_j = 0`.

### `ResourceAware`
- **Module**: `algorithms/heuristics/resource_aware.py` — Howe et al., arXiv:2610.30482 (no reference code)
- **Core idea**: For each job in FIFO order, evaluates Plan A (intact on `q`), Plan B (cut into 2 halves, run sequentially on `q`), and Plan C (cut into 2 halves, spread across a subset of top-`k` QPUs by makespan-greedy Alg. 1), picking the lowest Eq. 2 score: `w_T(W + X) + w_F * F_p + w_C * C_p + w_Q(1 - F_hat)`.
- **Parameters & Estimates**: Uses `weights = 1`, `delta_F = delta_w = 0.1`, `delta_C = 0.05 s/QPU`, `w_qual = 0.01`, `top_k = 3` (not specified in paper). Reservations use batch slots per QPU (join a slot if its free qubits have a connected region of the job's width and the job doesn't lengthen it, else open a new slot).
- **Qubit placement**: the paper reserves "disjoint connected qubit subsets" but doesn't say which one a job gets; here the free region where the compiled job has the highest estimated fidelity (`region_choice="room"`: the one that leaves the largest connected set of free qubits, so more jobs share a QPU; suite `placement` measures the difference). `X`, `F_hat` and the run time are those of the job compiled there.
- **Paper differences**: `X` is per-shot (as in the paper), so the score does not account for added subexperiments; penalties resist cutting. Cuts eligible jobs into 2 equal halves to cost B/C and reverts parent cut fields if A wins; jobs cut by `PreSchedulePhase` take B or C.

### `FidelityGNN`
- **Module**: `algorithms/learned/fidelity_gnn.py` (model in `algorithms/learned/ml/fidelity_gnn.py`) — Fulginiti et al., SFWM @ SC26 (`arXiv:2609.09980`, code `github.com/1nnocenzo/pred-distr-tool`)
- **Core idea**: Places jobs in FIFO order onto `argmax_d (w * f_hat(c, d) - (1 - w) * s_d)` (Eq. 3), balancing predicted fidelity against machine load share `s_d`; schedules jobs within each device in descending `f_hat`, one job at a time.
- **Parameters & Model**: `w = 0.7` (`w = 0` gives round-robin skipping non-fitting devices). `predictor="exact"` (class default) uses `estimators.success_probability`; `predictor="gnn"` (used by the configs and the experiments) loads a 40-feature gate-DAG GraphSAGE (3 + 1 residual, GraphNorm, `mean|max|sum` readout, MLP `(512, 256, 128)`) from `checkpoints/FidelityGNN/model.pt`.
- **Notes**: Checkpoint achieves test `R^2 = 0.987`, `RMSE = 0.033` (on 20 validation workloads the chosen devices' true fidelity is `0.0021` below `exact`).

### `CutAndShoot` (not in the experiments)
- **Module**: `algorithms/heuristics/cut_and_shoot.py` — Bisicchia et al., IEEE TQE 2026 (extended from QCE 2024)
- **Core idea**: Cuts every eligible root circuit via the shared cutter (`cut_jobs`), allocates fragment shots using a Sec. III-B policy, then distributes each fragment's shots uniformly across every fitting machine. Queues are FIFO with a parent's fragments kept together, and carry no one-at-a-time dependencies, so the engine batches consecutive queued pieces that fit together (multi-programming).
- **Parameters**: `fragment_shot_policy` (`"multiplier"` default, plus `"divider"`, qubit- and 2q-gate-driven proportional/exponential with `alpha = 0.8`); uniform shot split and merge.
- **Paper differences**: The paper runs one circuit at a time; here each circuit is still cut and split on its own, but the pieces of the whole batch share the machines' queues. Uses the simulator's gate cuts (unless `scheduling.cut_type` says otherwise) rather than PennyLane wire cuts.

### `NoTaDS`
- **Module**: `algorithms/optimizers/notads.py` — Bhoumik et al., arXiv:2309.06005v3 (code `github.com/debasmita2102/NoTODS`)
- **Core idea**: Cuts every eligible root circuit into two halves (within cut budget), then solves an ILP (`scipy.optimize.milp`, `60 s` limit per ILP) minimising `sum X_ij * Q_ij * A_i` subject to `sum_i eta_i * t_i * X_ij <= tau` per device (Sec. 4.3); runs one piece at a time per device, FIFO.
- **Parameters & Estimates**: `l_ij` = mapomatic's least noisy layout of piece `i` on device `j` (`placement.best_placement`), with which the engine compiles the piece; `Q_ij = 1 - estimators.success_probability` of the piece compiled with it, `A_i = normalized(qubits * 2q_depth)`, `eta_i = subexperiments`, `t_i` from pre-compilation gate levels (`t1 = 1, t2 = 10`).
- **Paper differences**: Uses gate cuts instead of wire cuts. Because `tau = tau_min = max(eta * t)` is infeasible when jobs outnumber devices, a first ILP finds the smallest common feasible `tau` (adjusted by `tau_slack` or overridden by `tau`).

### `FitCut` (not in the experiments)
- **Module**: `algorithms/heuristics/fitcut.py` — Kan et al., QCE 2024 (`arXiv:2405.04514`, no reference code)
- **Core idea**: Builds a two-qubit gate graph, finds Louvain communities with `q_C <= 0.5 * max_capacity` (Eq. 4), performs bottom-up community moves reducing `(Obj_nc, Obj_ru)` lexicographically (Alg. 3), inserts wire cuts between partitions, and places pieces with Weighted Closest-First (Alg. 1: smallest fitting worker, then count balancing).
- **Notes**: Because `PreSchedulePhase` already gate-cuts oversized jobs, `FitCut` re-cuts their parents with `cut_marked_wires` and replaces the gate-cut pieces unless over the wire cut budget (`8` subexperiments per wire, logged in `cuts[name]["kept_gate_cut"]`). Fitting jobs run whole, one piece per machine in input order. The paper's input is one large circuit; here Weighted Closest-First places the pieces and the uncut jobs of the whole batch, and it is all that is left of `FitCut` when every job fits a machine.

### `Qonductor`
- **Module**: `algorithms/optimizers/qonductor.py` — Giortamis et al., SC 2025 (`arXiv:2408.04312`)
- **Core idea**: NSGA-II over a QPU-index vector optimising mean JCT (`f1`, Eq. 1) and mean error (`f2`), selecting one schedule via pseudo-weights (Eq. 2, pymoo L1 rule) closest to preference `(p_JCT, p_error)` = `(0.5, 0.5)`.
- **Parameters**: Integer SBX + PM (`pop = 100`, `<= 1000` generations), processed in cycles of `100` jobs (later cycles inherit earlier queue waiting times); one job at a time per QPU, FIFO.
- **Paper differences**: Uses calibration-baseline estimates (`estimators.success_probability` and `estimators.processing_time`) in place of the paper's unavailable regression estimator.

### `QOS`
- **Module**: `algorithms/heuristics/qos.py` — Giortamis et al., OSDI 2025 (code `github.com/TUM-DSE/QOS`)
- **Core idea**: Pairs jobs sharing a best QPU into a multi-programmed bundle if compatibility `qc = 0.25 * u_eff + 0.25 * ER_b + 0.5 * PA_b >= 0.75` (most compatible first) and one of its two policies finds qubits for both, then routes units along fidelity-ranked QPUs using the balanced policy `c*(f2/f1 - 1) - (1-c)*(t2/t1 - 1) + b*(u2/u1 - 1) > 0`.
- **Parameters & Estimates**: Fidelity = calibrated `prod(1 - eps)` of the compiled job (no T2/crosstalk in cost function, no error mitigator); `ER_b, PA_b` use `(1 - x1)(1 - x2)` products of Supermarq features; `c = b = 0.5` (paper Sec. 8 default; code uses `c = 0.7, b = 0`); runs one unit (single job or bundle) per QPU at a time.
- **Qubit placement**: every job gets mapomatic's layout, as in the code. *Restrict*: a pair is bundled as it is if its two layouts have a free qubit between them. *Re-evaluation*: otherwise both are placed again, on the two connected regions with a free qubit between them and the highest product of fidelities, and bundled if neither loses more than `epsilon`.
- **Paper differences**: the paper gives no value for `epsilon`; `0.1` is the loss it calls acceptable ("< 10%", Sec. 9.4). It doesn't say whether a re-evaluated pair must have the buffer too; it does here, since the paper asks it of "any two bundled Qernels". The published code stops short of both policies (they are called without arguments, and no loss is compared).

### `MTMB`
- **Module**: `algorithms/heuristics/mtmb.py` — Zheng et al., CMC 79(2) 2024 (doi `10.32604/cmc.2024.048956`, no reference code)
- **Core idea**: Takes the longest-waiting job as the main circuit, ranks the other waiting jobs by `(|depth - main depth|, qubits, multi-qubit gates)` and lets the top `K` join it on the machine with the shortest queue that fits the main circuit. Repeats until no job waits; each group is one batch.
- **Parameters**: `K` is 6 if the machines' queues hold more than twice as many jobs as still wait to be sent, 2 if they hold no more than those, else 4 (`parallelism` fixes it; 0 turns multi-programming off). `weights` = `(0.4, 0.3, 0.3)`, `buffer_hops = 1`.
- **Qubit placement**: main circuit first, then the others by decreasing number of two-qubit gates. Each takes the free connected region with the highest `SCORE = 0.4 D + 0.3 S + 0.3 M` (mean two-qubit, one-qubit and readout fidelity). Which qubit goes where inside the region is left to the compiler, since the paper does not say. Qubits within one hop of a placed circuit are closed; a circuit left without room waits for a later round.
- **Paper differences**: every job is in the submission queue before anything runs, so a machine's queue holds all jobs already sent to it and `K` grows as the batch is worked off. The paper says that queue length and the number of queued circuits estimate the waiting time, but gives no formula: here machines compare by queue length in circuit executions (a batch counts once per QPD subexperiment), then by the number of circuits. It counts `K` with the main circuit in Sec. 5.2.4 and without it in Sec. 4; the latter is used. What happens to a partner that finds no room is this repository's choice.

### `QCRAFT_Shotwise`
- **Module**: `algorithms/heuristics/qcraft_shotwise.py` — Bisicchia et al., Information and Software Technology 191, 2026 (doi `10.1016/j.infsof.2025.108005`, code `github.com/Qcraft-UEx/QCRAFT-Scheduler-Shotwise`)
- **Core idea**: Splits each job's shots evenly over every fitting machine (the code of `ShotwiseOnly`), then cuts each machine's queue into batches by AL-FIFO: the first circuit is always taken, and every later one that still fits is added.
- **Notes**: Compared with `ShotwiseOnly` only the batches differ. That one leaves them to the engine, so they depend on `scheduling.queue_policy`: `strict` stops at the first job that does not fit, `backfill` passes it. Here the algorithm makes them, and a batch starts when the whole previous one is done.
- **Paper differences**: the published scheduler sends a batch when a timer fires; here every job is queued before anything runs. The paper's second policy, Replica-based scheduling (copies of a circuit fill the idle qubits), is left out, since neither the paper nor the code says which circuits are copied or how often. Qubits are left to Qiskit, as in the code.

---

## Baseline Policies (`algorithms/baselines/reference_policies.py` & `heuristics/cut_and_shoot.py`)

Analysis group `baseline_policies`: simple baselines the reimplemented papers compare against so `planned_pairs` in `experiments/analysis.yaml` can test each paper's claims on identical workloads. All take jobs in arrival-then-input order, consider only fitting machines and break ties by input machine order. The policies in `reference_policies.py` use `estimators.processing_time` and (except `ParallelRoundRobin` and `QuCloudPlus`) run one job at a time per machine. The three `CutAndShoot` ablations measure load as assigned qubits x shots x circuit runs and, like `CutAndShoot`, let the engine batch consecutive queued jobs that fit together.

| Policy | Module | Rule |
| --- | --- | --- |
| `Greedy` | `baselines/reference_policies.py` | Earliest-free fitting machine (covers QuFlex Sequential RR). Also stands for Qonductor's FCFS, but the paper does not say how FCFS picks a machine, and the verdict depends on the reading: against `Greedy` Qonductor's turnaround is longer, against `BestFidelity` it is shorter. |
| `Random` | `baselines/reference_policies.py` | Uniformly random fitting machine seeded by `seed` (QCOEM). |
| `RoundRobin` | `baselines/reference_policies.py` | Cyclic machine pointer, skipping machines a job doesn't fit (QCOEM, FidelityGNN `w = 0`). |
| `ParallelRoundRobin` | `baselines/reference_policies.py` | Next idle machine takes as many queued jobs as fit within 75% of its qubits as one batch (QuFlex). |
| `BestFidelity` | `baselines/reference_policies.py` | Highest `estimators.success_probability`, ignoring load (FidelityGNN Oracle, NoTaDS whole-on-best-device). Qiskit places its qubits; NoTaDS's own baseline also had mapomatic's layout, so compare the two with `NoTaDS`'s `qubit_placement=False` as well. |
| `SEF` | `baselines/reference_policies.py` | Lowest device-average gate error, regardless of job (Smallest Error First, from QFOR, which is not reimplemented). |
| `FDF` | `baselines/reference_policies.py` | Shortest device-average gate duration (Fastest Duration First, from QFOR). |
| `QuCloudPlus` | `baselines/reference_policies.py` | QuCloud+ (Liu & Dou, ACM TACO 2024, Alg. 5; Alg. 6 in arXiv:2207.14483v1) as adapted by QGroup/QuFlex: idle machine pairs queue head with candidates by `1 / (qubits * S(\|Δdepth\|))`, within 75% qubits and `<= 0.15` EPST loss. Every workload gets QuCloud+'s qubit partition and allocation (Alg. 1-3, or 1-4 in the arXiv version, `baselines/qucloud_mapping.py`, omega = 0.4, no crosstalk term: the backends have no such data); its router X-SWAP is not reproduced, Qiskit routes. |
| `Vanilla` | `heuristics/cut_and_shoot.py` | `CutAndShoot` ablation with both cutting and shot splitting disabled (least-loaded fitting machine). |
| `CutOnly` | `heuristics/cut_and_shoot.py` | `CutAndShoot` ablation with cutting enabled and shot splitting disabled (fragments stay on one least-loaded machine). |
| `ShotwiseOnly` | `heuristics/cut_and_shoot.py` | `CutAndShoot` ablation with cutting disabled and uniform shot splitting enabled. |
