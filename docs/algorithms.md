# Scheduling algorithms

Every algorithm the simulator ships, grouped by role, with the modelling choices made where its paper leaves something open. The developer template is in [`src/qsched/algorithms/README.md`](../src/qsched/algorithms/README.md); the analysis groups (`ours`, `baseline_policies`, `offline_native`, `online_adapted`, and the overlapping `ours_vs_offline`) are defined in [`experiments/analysis.yaml`](../experiments/analysis.yaml).

> Paths such as `pipeline/execution/orchestrator.py` are relative to `src/qsched/`;
> paths that start with a top-level directory (`configs/`, `experiments/`, `checkpoints/`) are relative to the repository root.

## Algorithm contract

An algorithm is a class decorated with `@register_algorithm("Name")` (one exact, case-sensitive name; there are no aliases) whose `execute(scheduler_job, machines)` returns a `dict[str, SchedulerJobInfo]`; `machines` is a `dict[str, MachineCharacteristic]`. The engine never calls `execute` with no jobs (`SchedulePhase` passes an empty batch through), so an algorithm may assume at least one. The pipeline types an algorithm as the `SchedulingAlgorithm` Protocol (`algorithms/registry.py`), which any class with that `execute` satisfies. See `src/qsched/algorithms/README.md` for a template. The rules that aren't obvious:

- **Add its name and module to `ALGORITHM_MODULES` in `src/qsched/algorithms/__init__.py`.** Registration happens when the module is imported; `get_algorithm(name)` imports only that algorithm's module (before the schedule phase starts timing), so a run doesn't load the other algorithms' dependencies, and an algorithm missing from the map doesn't exist. `tests/algorithms/test_algorithm_registry.py` checks the map against what the modules register.
- **Set `assigned_machine` on every returned job.** An unassigned job never enters a queue, and the run ends with `RuntimeError: Cannot make progress`. Set `dispatch_order` too; it sorts each machine's queue.
- **Return the dict the engine should run.** Algorithms that cut circuits replace parents with children in the returned dict, so the return value is not necessarily the input.
- **Cut with `SchedulingCutterHelper`**, as described below.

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

## Offline-native: Offline Batch Cluster Schedulers

Papers that schedule an offline batch across a heterogeneous cluster of independent QPUs, the problem this simulator studies (analysis group `offline_native`).

### `QGroup`
- **Module**: `algorithms/optimizers/qgroup.py` — Orenstein & Chaudhary, QCE 2024
- **Core idea**: Dynamic-programming job grouping combined with a BILP/MILP (`scipy.optimize.milp`) over execution workloads (`X`). One batch runs per workload; jobs spanning multiple workloads are split into shot shards.
- **Parameters & Estimates**: Per-shot runtime = sum of calibrated gate durations of the compiled job (`× r` for a cut subcircuit); EPST (QuCloud+) from calibration on the qubits assigned inside its workload; `m = 0.748`, `d = 1.8 s`, `time_limit = 30 s`.
- **Paper differences**: Uses `eta = 1.0` instead of the paper's `0.75` (5-qubit devices), and omits the paper's 50-job scheduling window. If the BINLP hits `time_limit`, keeps its best feasible schedule or falls back to `FastSchedule`.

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
- **Why not Eq. 11**: it charges the whole schedule's cost at every step, so terminating at once is the optimal policy (best return on all 10 validation workloads checked, even where one move saves 22%). The policy trained on it (`checkpoints/SCIM_MILQ_RL/paper_reward/`, 1M steps, 22 identical validation rollouts) terminates at step 1 and returns the FFD start; the prototype computes the same reward.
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
- **Parameters & Estimates**: Uses `weights = 1`, `delta_F = delta_w = 0.1`, `delta_C = 0.05 s/QPU`, `w_qual = 0.01`, `top_k = 3` (not specified in paper). Reservations use batch slots per QPU (join a slot if it fits without lengthening it, else open a new slot).
- **Paper differences**: `X` is per-shot (as in the paper), so the score does not account for added subexperiments; penalties resist cutting. Cuts eligible jobs into 2 equal halves to cost B/C and reverts parent cut fields if A wins; jobs cut by `PreSchedulePhase` take B or C.

### `FidelityGNN`
- **Module**: `algorithms/learned/fidelity_gnn.py` (model in `algorithms/learned/ml/fidelity_gnn.py`) — Fulginiti et al., SFWM @ SC26 (`arXiv:2609.09980`, code `github.com/1nnocenzo/pred-distr-tool`)
- **Core idea**: Places jobs in FIFO order onto `argmax_d (w * f_hat(c, d) - (1 - w) * s_d)` (Eq. 3), balancing predicted fidelity against machine load share `s_d`; schedules jobs within each device in descending `f_hat`, one job at a time.
- **Parameters & Model**: `w = 0.7` (`w = 0` gives round-robin skipping non-fitting devices). `predictor="exact"` (class default) uses `estimators.success_probability`; `predictor="gnn"` (used by the configs and the experiments) loads a 40-feature gate-DAG GraphSAGE (3 + 1 residual, GraphNorm, `mean|max|sum` readout, MLP `(512, 256, 128)`) from `checkpoints/FidelityGNN/model.pt`.
- **Notes**: Checkpoint achieves test `R^2 = 0.987`, `RMSE = 0.033` (on 20 validation workloads the chosen devices' true fidelity is `0.0021` below `exact`).

### `CutAndShoot`
- **Module**: `algorithms/heuristics/cut_and_shoot.py` — Bisicchia et al., IEEE TQE 2026 (extended from QCE 2024)
- **Core idea**: Cuts every eligible root circuit via the shared cutter (`cut_jobs`), allocates fragment shots using a Sec. III-B policy, then distributes each fragment's shots uniformly across every fitting machine. Queues are FIFO with a parent's fragments kept together, and carry no one-at-a-time dependencies, so the engine batches consecutive queued pieces that fit together (multi-programming).
- **Parameters**: `fragment_shot_policy` (`"multiplier"` default, plus `"divider"`, qubit- and 2q-gate-driven proportional/exponential with `alpha = 0.8`); uniform shot split and merge.
- **Paper differences**: Uses the simulator's gate cuts (unless `scheduling.cut_type` says otherwise) rather than PennyLane wire cuts.

### `NoTaDS`
- **Module**: `algorithms/optimizers/notads.py` — Bhoumik et al., arXiv:2309.06005v3 (code `github.com/debasmita2102/NoTODS`)
- **Core idea**: Cuts every eligible root circuit into two halves (within cut budget), then solves an ILP (`scipy.optimize.milp`, `60 s` limit per ILP) minimising `sum X_ij * Q_ij * A_i` subject to `sum_i eta_i * t_i * X_ij <= tau` per device (Sec. 4.3); runs one piece at a time per device, FIFO.
- **Parameters & Estimates**: `Q_ij = 1 - estimators.success_probability`, `A_i = normalized(qubits * 2q_depth)`, `eta_i = subexperiments`, `t_i` from pre-compilation gate levels (`t1 = 1, t2 = 10`).
- **Paper differences**: Uses gate cuts instead of wire cuts. Because `tau = tau_min = max(eta * t)` is infeasible when jobs outnumber devices, a first ILP finds the smallest common feasible `tau` (adjusted by `tau_slack` or overridden by `tau`).

### `FitCut`
- **Module**: `algorithms/heuristics/fitcut.py` — Kan et al., QCE 2024 (`arXiv:2405.04514`, no reference code)
- **Core idea**: Builds a two-qubit gate graph, finds Louvain communities with `q_C <= 0.5 * max_capacity` (Eq. 4), performs bottom-up community moves reducing `(Obj_nc, Obj_ru)` lexicographically (Alg. 3), inserts wire cuts between partitions, and places pieces with Weighted Closest-First (Alg. 1: smallest fitting worker, then count balancing).
- **Notes**: Because `PreSchedulePhase` already gate-cuts oversized jobs, `FitCut` re-cuts their parents with `cut_marked_wires` and replaces the gate-cut pieces unless over the wire cut budget (`8` subexperiments per wire, logged in `cuts[name]["kept_gate_cut"]`). Fitting jobs run whole, one piece per machine in input order.

---

## Online-adapted: Online Cluster Schedulers

Online algorithms from the literature evaluated under the same cluster model (whole batch given at `t = 0`), outside the arrival model they were designed for (analysis group `online_adapted`).

### `Qonductor`
- **Module**: `algorithms/optimizers/qonductor.py` — Giortamis et al., SC 2025 (`arXiv:2408.04312`)
- **Core idea**: NSGA-II over a QPU-index vector optimising mean JCT (`f1`, Eq. 1) and mean error (`f2`), selecting one schedule via pseudo-weights (Eq. 2, pymoo L1 rule) closest to preference `(p_JCT, p_error)` = `(0.5, 0.5)`.
- **Parameters**: Integer SBX + PM (`pop = 100`, `<= 1000` generations), processed in cycles of `100` jobs (later cycles inherit earlier queue waiting times); one job at a time per QPU, FIFO.
- **Paper differences**: Uses calibration-baseline estimates (`estimators.success_probability` and `estimators.processing_time`) in place of the paper's unavailable regression estimator.

### `QOS`
- **Module**: `algorithms/heuristics/qos.py` — Giortamis et al., OSDI 2025 (code `github.com/TUM-DSE/QOS`)
- **Core idea**: Pairs jobs sharing a best QPU into a multi-programmed bundle if compatibility `qc = 0.25 * u_eff + 0.25 * ER_b + 0.5 * PA_b >= 0.75` and `width1 + width2 + 1` buffer qubit fits (most compatible first), then routes units along fidelity-ranked QPUs using the balanced policy `c*(f2/f1 - 1) - (1-c)*(t2/t1 - 1) + b*(u2/u1 - 1) > 0`.
- **Parameters & Estimates**: Fidelity = calibrated `prod(1 - eps)` of the compiled job (no T2/crosstalk in cost function, no error mitigator); `ER_b, PA_b` use `(1 - x1)(1 - x2)` products of Supermarq features; `c = b = 0.5` (paper Sec. 8 default; code uses `c = 0.7, b = 0`); runs one unit (single job or bundle) per QPU at a time.

### `Ravi`
- **Module**: `algorithms/heuristics/ravi.py` — Ravi, Smith, Murali & Chong, QCE 2021 (`arXiv:2203.13260`)
- **Core idea**: Places jobs sequentially onto the machine maximising `U = (+1) * F_hat + (-1) * Q_m / Q_max`; one job at a time per machine, FIFO.
- **Parameters & Estimates**: `F_hat = estimators.success_probability`, `E = estimators.processing_time`, `Q_m` = queued `E` on `m`, `Q_max` = whole batch run back-to-back on each job's fastest machine (overridable via `max_queue_time`). `policy` supports `only_fid` / `only_wt` baselines.
- **Paper differences**: Signed `{−1, 0, 1}` utility used because the paper omits regression coefficients and feature normalisation; QoS and calibration-crossover features are `0`.

### `Appel`
- **Module**: `algorithms/heuristics/appel.py` — Appel, arXiv:2611.27927 (code `github.com/anapaulaappel/QPUScheduler`)
- **Core idea**: In arrival order, estimates `ESP_hat` on the `{u, cx}` circuit (using VF2 interaction-graph embedding with greedy fallback for SWAP count `S`, `alpha = 0.28`), filters devices with `ESP_hat - margin >= tau` (`0.7`, `margin = 0`), picks earliest expected completion (`E11`), compiles and re-checks Eq. 2, rolling back up to 3 times.
- **Paper differences**: Jobs where no device meets `tau` fall back to the best-estimate device (recorded in `below_threshold`) instead of being dropped, keeping job totals comparable; runs one job per QPU, FIFO.

### `DRLQ`
- **Module**: `algorithms/learned/drlq.py` (env in `algorithms/learned/ml/{placement_env,drlq}.py`) — Nguyen, Usman & Buyya, IEEE CLOUD 2024 (`arXiv:2407.02748`, QSimPy)
- **Core idea**: Rainbow DQN (`(256, 256)` tanh trunk, dueling noisy heads, C51 10 atoms in `[-10, 10]`) placing one FIFO task per step onto a QNode index; invalid-capacity picks reschedule to the back of the queue (`> 10` attempts force earliest-free fitting QNode). One job per QNode.
- **Parameters & Reward**: Observation `[arrival=0, qubits, layers, kappa]` + per-QNode `[qubits, D1CPS, next_free]` scaled to `[-1, 1]`; `t_exec = layers * shots / D1CPS` (Eq. 2); reward `(1/t)(1 - 0.1*kappa)` on success, `-10(1 + 0.1*kappa)` on fail (Eq. 12).
- **Feature scaling (ours)**: bounds fit this benchmark, not QSimPy's: qubits / 10 (linear), kappa / `max_attempts`, layers / 1e3 and times / 1e4 s on a log scale, D1CPS / 1e4. QSimPy's bounds (500 qubits, 1e6 layers) were set for 127-qubit QNodes; on 5-7 qubit machines they left every feature within 0.03 of -1, and the 4-machine network sent every task to the 7-qubit machine (the only choice never penalised; 20 identical validation rollouts over 100k steps).
- **Checkpoints & Training**: `model_path` directory loads `machines_<N>/model.pt` per cluster size (`experiments/train/drlq.py`, trained with `lr = 1e-3`). With the scaling above the best checkpoint of every size beats Greedy on the paper's return (40 validation workloads: 1.52 vs 1.11, 2.07 vs 1.54, 2.33 vs 2.13, 2.74 vs 2.73 for 2, 3, 4, 6 QNodes) with no failed placement, but not on total completion time (5766 vs 5611 s at 2 QNodes, about 1.4-2x Greedy's elsewhere): `1/t` per task is not the completion time.

### `QFOR`
- **Module**: `algorithms/learned/qfor.py` (env in `algorithms/learned/ml/qfor.py`) — Nguyen, Usman & Buyya, ACM TQC 2026 (`arXiv:2508.04974`)
- **Core idea**: Shares `DRLQ`'s placement loop, trained with SB3 PPO on a fidelity-and-time reward `F_score - beta * T / T_bound` (Eq. 17; `beta = 0.5`, `P_fail = -1`).
- **Parameters & Model**: `F_score = 0.8 * F / F' + 0.1 * complexity + 0.1 * rank` (Eqs. 4–7), `F = prod(1 - eps)` (Eq. 3), `T_exec = shots * critical_path_gate_time` (Eq. 8). Normalised `[0, 1]` state covers task features and per-QNode queue/error/duration stats.
- **Checkpoint**: `checkpoints/QFOR/model.zip` (`experiments/train/qfor.py`); on validation, improves return over `Greedy` (+3 fidelity points at ~60% longer makespan).

---

## Baseline Policies (`algorithms/baselines/reference_policies.py` & `heuristics/cut_and_shoot.py`)

Analysis group `baseline_policies`: simple baselines the reimplemented papers compare against so `planned_pairs` in `experiments/analysis.yaml` can test each paper's claims on identical workloads. All take jobs in arrival-then-input order, consider only fitting machines and break ties by input machine order. The policies in `reference_policies.py` use `estimators.processing_time` and (except `ParallelRoundRobin` and `QuCloudPlus`) run one job at a time per machine. The three `CutAndShoot` ablations measure load as assigned qubits x shots x circuit runs and, like `CutAndShoot`, let the engine batch consecutive queued jobs that fit together.

| Policy | Module | Rule |
| --- | --- | --- |
| `Greedy` | `baselines/reference_policies.py` | Earliest-free fitting machine (covers DRLQ Greedy, QFOR FAN, Ravi Only-WT, QuFlex Sequential RR, Qonductor FCFS, Appel shortest queue). |
| `Random` | `baselines/reference_policies.py` | Uniformly random fitting machine seeded by `seed` (QCOEM, DRLQ, Appel). |
| `RoundRobin` | `baselines/reference_policies.py` | Cyclic machine pointer, skipping machines a job doesn't fit (QCOEM, DRLQ, QFOR, FidelityGNN `w = 0`). |
| `ParallelRoundRobin` | `baselines/reference_policies.py` | Next idle machine takes as many queued jobs as fit within 75% of its qubits as one batch (QuFlex). |
| `BestFidelity` | `baselines/reference_policies.py` | Highest `estimators.success_probability`, ignoring load (Ravi Only-Fid, FidelityGNN Oracle, NoTaDS whole-on-best-device). |
| `SEF` | `baselines/reference_policies.py` | Lowest device-average gate error, regardless of job (QFOR Smallest Error First, Appel raw device fidelity). |
| `FDF` | `baselines/reference_policies.py` | Shortest device-average gate duration (QFOR Fastest Duration First). |
| `QuCloudPlus` | `baselines/reference_policies.py` | QuCloud+ (Liu & Dou, Alg. 6) as adapted by QGroup/QuFlex: idle machine pairs queue head with candidates by `1 / (qubits * S(\|Δdepth\|))`, within 75% qubits and `<= 0.15` EPST loss. |
| `Vanilla` | `heuristics/cut_and_shoot.py` | `CutAndShoot` ablation with both cutting and shot splitting disabled (least-loaded fitting machine). |
| `CutOnly` | `heuristics/cut_and_shoot.py` | `CutAndShoot` ablation with cutting enabled and shot splitting disabled (fragments stay on one least-loaded machine). |
| `ShotwiseOnly` | `heuristics/cut_and_shoot.py` | `CutAndShoot` ablation with cutting disabled and uniform shot splitting enabled. |
