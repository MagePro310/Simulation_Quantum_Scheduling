"""Scheduling algorithms.

`ALGORITHM_MODULES` maps every built-in algorithm name to the module that registers
it (`@register_algorithm` runs when the module is imported). `get_algorithm(name)`
imports only that module, so a run doesn't load the dependencies of the other
algorithms (scipy.optimize, highspy, pymoo, ...). A new algorithm module must be
added to the map. See README.md in this directory for the algorithm contract.

Modules are organized into category subpackages:
- `baselines/`: FFD variants, LPT (group `ours`), and baseline policies
- `heuristics/`: domain heuristics and utility/shot-splitting schedulers
- `optimizers/`: MILP/ILP, NSGA-II/III, and scatter-search optimizers
- `learned/`: schedulers that use trained ML/RL models (their torch code is in
  `learned/ml/`, imported lazily)
"""

_BASELINES = "qsched.algorithms.baselines"
_HEURISTICS = "qsched.algorithms.heuristics"
_OPTIMIZERS = "qsched.algorithms.optimizers"
_LEARNED = "qsched.algorithms.learned"

ALGORITHM_MODULES: dict[str, str] = {
    # baselines
    "FFD": f"{_BASELINES}.ffd",
    "FFD_v2": f"{_BASELINES}.ffd_v2",
    "Adaptive_FFD": f"{_BASELINES}.adaptive_ffd",
    "LPT": f"{_BASELINES}.lpt",
    "Greedy": f"{_BASELINES}.reference_policies",
    "Random": f"{_BASELINES}.reference_policies",
    "RoundRobin": f"{_BASELINES}.reference_policies",
    "ParallelRoundRobin": f"{_BASELINES}.reference_policies",
    "BestFidelity": f"{_BASELINES}.reference_policies",
    "SEF": f"{_BASELINES}.reference_policies",
    "FDF": f"{_BASELINES}.reference_policies",
    "QuCloudPlus": f"{_BASELINES}.reference_policies",
    # heuristics
    "Appel": f"{_HEURISTICS}.appel",
    "CutAndShoot": f"{_HEURISTICS}.cut_and_shoot",
    "CutOnly": f"{_HEURISTICS}.cut_and_shoot",
    "ShotwiseOnly": f"{_HEURISTICS}.cut_and_shoot",
    "Vanilla": f"{_HEURISTICS}.cut_and_shoot",
    "FitCut": f"{_HEURISTICS}.fitcut",
    "QOS": f"{_HEURISTICS}.qos",
    "Ravi": f"{_HEURISTICS}.ravi",
    "ResourceAware": f"{_HEURISTICS}.resource_aware",
    # optimizers
    "MILQ": f"{_OPTIMIZERS}.milq",
    "NoTaDS": f"{_OPTIMIZERS}.notads",
    "QCOEM": f"{_OPTIMIZERS}.qcoem",
    "QGroup": f"{_OPTIMIZERS}.qgroup",
    "Qonductor": f"{_OPTIMIZERS}.qonductor",
    "QuFlex": f"{_OPTIMIZERS}.quflex",
    "SCIM_MILQ_Meta": f"{_OPTIMIZERS}.scim_milq_meta",
    # learned
    "DRLQ": f"{_LEARNED}.drlq",
    "FidelityGNN": f"{_LEARNED}.fidelity_gnn",
    "QFOR": f"{_LEARNED}.qfor",
    "SCIM_MILQ_RL": f"{_LEARNED}.scim_milq_rl",
}
