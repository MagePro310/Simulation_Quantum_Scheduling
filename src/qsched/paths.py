"""Repository locations used as defaults (configs, checkpoints, outputs).

The package is installed in editable mode from the repository (src layout), so the
project root is two levels above this package.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIGS_DIR / "default_batch.yaml"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MATRIX_PATH = EXPERIMENTS_DIR / "generate.yaml"  # what to simulate
ANALYSIS_PATH = EXPERIMENTS_DIR / "analysis.yaml"  # how to read it
TRAINING_WORKLOADS_PATH = EXPERIMENTS_DIR / "train" / "workloads.yaml"
RUN_STORE_DIR = EXPERIMENTS_DIR / "results" / "store"
