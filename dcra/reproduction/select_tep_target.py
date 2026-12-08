"""Rank GC targets with pre-test data and print held-out residual diagnostics."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import save_json, write_csv
from dcra.data.tep import FEATURES


RESULTS = OUTPUT_ROOT / "residual_folds"
GC_COLUMNS = tuple(f"XMEAS({i})" for i in range(23, 42))


def refresh_rows(values):
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    if len(changes) < 2 or not np.all(np.diff(changes) == changes[0]):
        raise ValueError("GC does not have a regular refresh phase beginning with the initial record")
    step = int(changes[0])
    if step not in (2, 5) or len(changes) + 1 != len(values) // step:
        raise ValueError(f"Unexpected GC cadence: {step}")
    return np.r_[0, changes], step * 3


def autocorrelation(values, lag):
    return float(np.corrcoef(values[:-lag], values[lag:])[0, 1])


def fault_ratio(values, status):
    return float(values[status != 0].std(ddof=1) / values[status == 0].std(ddof=1))


def diagnose(path, output):
    frame = pd.read_parquet(path, columns=["STATUS", *FEATURES, *GC_COLUMNS])
    all_x = frame.loc[:, list(FEATURES)].to_numpy(dtype=np.float64)
    all_states = frame["STATUS"].to_numpy()
    x_by_cadence = {}
    results = []
    for target in GC_COLUMNS:
        original = frame[target].to_numpy(dtype=np.float64)
        rows, minutes = refresh_rows(original)
        y, status = original[rows], all_states[rows]
        train_stop, val_stop = int(len(y) * .40), int(len(y) * .55)
        if minutes not in x_by_cadence:
            x = all_x[rows]
            x_by_cadence[minutes] = StandardScaler().fit(x[:train_stop]).transform(x)
        x = x_by_cadence[minutes]
        model = Ridge(alpha=1.0).fit(x[:train_stop], y[:train_stop])
        residual = y[train_stop:] - model.predict(x[train_stop:])
        cut = val_stop - train_stop
        val_acf = autocorrelation(residual[:cut], 1)
        val_ratio = fault_ratio(y[train_stop:val_stop], status[train_stop:val_stop])
        results.append({"target": target, "refresh_minutes": minutes, "aligned_rows": len(rows),
                        "fault_normal_std_ratio": fault_ratio(y, status),
                        "lag1": autocorrelation(y, 1), "lag4": autocorrelation(y, 4),
                        "validation_residual_lag1": val_acf, "validation_fault_normal_std_ratio": val_ratio,
                        "test_residual_lag1": autocorrelation(residual[cut:], 1),
                        "selection_score": max(0.0, val_acf) * max(0.0, np.log(val_ratio))})
    results.sort(key=lambda row: row["selection_score"], reverse=True)
    for rank, row in enumerate(results, 1):
        row["rank"] = rank
    selected = next(row["target"] for row in results if row["target"] != "XMEAS(38)")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "tep_target_screen.csv", results)
    save_json(output / "tep_target_screen.json", {"selected_targets": ["XMEAS(38)", selected], "ranking": results,
              "rule": "max(0, validation residual lag-1) times max(0, log(validation fault-to-normal std ratio)); test lag-1 is diagnostic."})
    for row in results[:6]:
        print(f"{row['rank']} {row['target']} interval={row['refresh_minutes']}m score={row['selection_score']:.6f} "
              f"test residual lag-1={row['test_residual_lag1']:.6f}")
    print(f"Selected XMEAS(38) and {selected}", flush=True)
    return selected


if __name__ == "__main__":
    diagnose(DATA / "raw/tep/python_data_1year.parquet", RESULTS)
