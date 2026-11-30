"""Scheduling algorithms.

Importing this package registers every algorithm with the registry
(`@register_algorithm` runs at import time), so a new algorithm module must be
imported here. See README.md in this directory for the algorithm contract.
"""

from qsched.algorithms.common import estimate_job_duration, merge_dependencies
from qsched.algorithms.interfaces import ScheduleAlgorithmProtocol
from qsched.algorithms.registry import get_algorithm, list_algorithms, register_algorithm
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

from qsched.algorithms.adaptive_ffd import Adaptive_FFD
from qsched.algorithms.appel import Appel
from qsched.algorithms.baselines import (
    FDF,
    SEF,
    BestFidelity,
    Greedy,
    ParallelRoundRobin,
    QuCloudPlus,
    Random,
    RoundRobin,
)
from qsched.algorithms.cut_and_shoot import CutAndShoot, CutOnly, ShotwiseOnly, Vanilla
from qsched.algorithms.drlq import DRLQ
from qsched.algorithms.ffd import FFD, FFDBin
from qsched.algorithms.ffd_v2 import FFD_v2
from qsched.algorithms.fidelity_gnn import FidelityGNN
from qsched.algorithms.fitcut import FitCut
from qsched.algorithms.lpt import LPT, LPTMachine
from qsched.algorithms.milq import MILQ
from qsched.algorithms.notads import NoTaDS
from qsched.algorithms.qcoem import QCOEM
from qsched.algorithms.qfor import QFOR
from qsched.algorithms.qgroup import QGroup
from qsched.algorithms.qonductor import Qonductor
from qsched.algorithms.qos import QOS
from qsched.algorithms.quflex import QuFlex
from qsched.algorithms.ravi import Ravi
from qsched.algorithms.resource_aware import ResourceAware
from qsched.algorithms.scim_milq_meta import SCIM_MILQ_Meta
from qsched.algorithms.scim_milq_rl import SCIM_MILQ_RL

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
