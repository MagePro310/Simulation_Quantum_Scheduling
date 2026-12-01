"""Scheduling algorithms.

Importing this package registers every algorithm with the registry
(`@register_algorithm` runs at import time), so a new algorithm module must be
imported here. See README.md in this directory for the algorithm contract.

Modules are organized into category subpackages:
- `baselines/`: FFD variants, LPT, and reference policies
- `heuristics/`: domain heuristics and utility/shot-splitting schedulers
- `optimizers/`: MILP/ILP, NSGA-II/III, and scatter-search optimizers
- `learned/`: schedulers that use trained ML/RL models (their torch code is in
  `learned/ml/`, imported lazily)
"""

from qsched.algorithms.common import estimate_job_duration, merge_dependencies
from qsched.algorithms.interfaces import ScheduleAlgorithmProtocol
from qsched.algorithms.registry import get_algorithm, list_algorithms, register_algorithm
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

from qsched.algorithms.baselines.adaptive_ffd import Adaptive_FFD
from qsched.algorithms.baselines.reference_policies import (
    FDF,
    SEF,
    BestFidelity,
    Greedy,
    ParallelRoundRobin,
    QuCloudPlus,
    Random,
    RoundRobin,
)
from qsched.algorithms.baselines.ffd import FFD, FFDBin
from qsched.algorithms.baselines.ffd_v2 import FFD_v2
from qsched.algorithms.baselines.lpt import LPT, LPTMachine

from qsched.algorithms.heuristics.appel import Appel
from qsched.algorithms.heuristics.cut_and_shoot import CutAndShoot, CutOnly, ShotwiseOnly, Vanilla
from qsched.algorithms.heuristics.fitcut import FitCut
from qsched.algorithms.heuristics.qos import QOS
from qsched.algorithms.heuristics.ravi import Ravi
from qsched.algorithms.heuristics.resource_aware import ResourceAware

from qsched.algorithms.optimizers.milq import MILQ
from qsched.algorithms.optimizers.notads import NoTaDS
from qsched.algorithms.optimizers.qcoem import QCOEM
from qsched.algorithms.optimizers.qgroup import QGroup
from qsched.algorithms.optimizers.qonductor import Qonductor
from qsched.algorithms.optimizers.quflex import QuFlex
from qsched.algorithms.optimizers.scim_milq_meta import SCIM_MILQ_Meta

from qsched.algorithms.learned.drlq import DRLQ
from qsched.algorithms.learned.fidelity_gnn import FidelityGNN
from qsched.algorithms.learned.qfor import QFOR
from qsched.algorithms.learned.scim_milq_rl import SCIM_MILQ_RL

__all__ = [
    "ScheduleAlgorithmProtocol",
    "SchedulingCutterHelper",
    "estimate_job_duration",
    "merge_dependencies",
    "register_algorithm",
    "get_algorithm",
    "list_algorithms",
    "FFD",
    "FFDBin",
    "FFD_v2",
    "Adaptive_FFD",
    "LPT",
    "LPTMachine",
    "QGroup",
    "QuFlex",
    "MILQ",
    "SCIM_MILQ_Meta",
    "SCIM_MILQ_RL",
    "QCOEM",
    "ResourceAware",
    "FidelityGNN",
    "Qonductor",
    "QOS",
    "Ravi",
    "Appel",
    "DRLQ",
    "QFOR",
    "CutAndShoot",
    "NoTaDS",
    "FitCut",
    "Greedy",
    "Random",
    "RoundRobin",
    "ParallelRoundRobin",
    "BestFidelity",
    "SEF",
    "FDF",
    "Vanilla",
    "CutOnly",
    "ShotwiseOnly",
    "QuCloudPlus",
]
