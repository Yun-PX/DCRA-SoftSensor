"""Locations used by the paper reproduction commands."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DCRA_DATA_DIR", ROOT / "data")).resolve()
RESULTS = Path(os.environ.get("DCRA_RESULTS_DIR", ROOT / "results")).resolve()
CHECKPOINTS = Path(os.environ.get("DCRA_CHECKPOINTS_DIR", ROOT / "checkpoints")).resolve()
HISTORY = ("gas_baselines", "initial_fits", "residual_folds", "trajectory_gate",
           "trajectory_hedge", "comparator_fits", "benchmark")

