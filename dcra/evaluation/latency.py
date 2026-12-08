"""Prediction agreement between offline and timed causal replays."""
import numpy as np
from dcra.methods._trajectory_gate import GraphBackbone


def assert_agreement(differences, tolerance=0.015):
    if not differences or not np.isfinite(list(differences.values())).all() or max(differences.values()) > tolerance:
        raise RuntimeError(f"Independent streaming disagreement: {differences}")

