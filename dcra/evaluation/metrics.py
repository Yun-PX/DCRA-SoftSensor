"""Prequential error and 200-step negative-transfer metrics."""
import math

import numpy as np
from sklearn.metrics import r2_score

SCORE_WINDOW = 200


def summarize(y_raw, predictions, squared_error, latency, frozen_windows=None):
    windows = np.array([
        np.sqrt(squared_error[start:start + SCORE_WINDOW].mean())
        for start in range(0, len(squared_error), SCORE_WINDOW)
    ])
    worst_count = math.ceil(0.1 * len(windows))
    metrics = {
        "rmse": float(np.sqrt(squared_error.mean())),
        "mae": float(np.mean(np.abs(predictions - y_raw))),
        "r2": float(r2_score(y_raw, predictions)),
        "worst_10pct_rmse": float(np.sort(windows)[-worst_count:].mean()),
        "ntr": float(np.mean(windows > frozen_windows)) if frozen_windows is not None else 0.0,
        "latency_ms_per_step": latency,
    }
    return metrics, windows
