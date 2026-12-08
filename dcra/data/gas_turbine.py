"""Chronological Gas Turbine splits with training-only normalization."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURES = ("AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP")
TARGETS = ("NOX", "CO")
ANNUAL_ROWS = {2011: 7411, 2012: 7628, 2013: 7152, 2014: 7158, 2015: 7384}
WINDOW = 24


@dataclass(frozen=True)
class Split:
    sequences: np.ndarray
    y_scaled: np.ndarray
    y_raw: np.ndarray
    x_raw: np.ndarray


@dataclass(frozen=True)
class GasTurbine:
    train: Split
    validation: Split
    test: Split
    x_scaler: StandardScaler
    y_scaler: StandardScaler


def load_gas_turbine(raw: Path, target: str) -> GasTurbine:
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target}")
    annual = []
    for year, expected_rows in ANNUAL_ROWS.items():
        frame = pd.read_csv(raw / f"gt_{year}.csv", usecols=[*FEATURES, target])
        if len(frame) != expected_rows or frame.isna().any().any():
            raise ValueError(f"Unexpected rows or missing values in gt_{year}.csv")
        annual.append(frame)
    frame = pd.concat(annual, ignore_index=True)
    train_stop = ANNUAL_ROWS[2011] + ANNUAL_ROWS[2012]
    validation_stop = train_stop + ANNUAL_ROWS[2013] // 2
    x_raw = frame.loc[:, list(FEATURES)].to_numpy(dtype=np.float64)
    y_raw = frame[target].to_numpy(dtype=np.float64)
    if not np.isfinite(x_raw).all() or not np.isfinite(y_raw).all():
        raise ValueError("Gas Turbine inputs or target contain nonfinite values")
    x_scaler = StandardScaler().fit(x_raw[:train_stop])
    y_scaler = StandardScaler().fit(y_raw[:train_stop, None])
    x = x_scaler.transform(x_raw).astype(np.float32)
    y = y_scaler.transform(y_raw[:, None]).ravel().astype(np.float32)
    sequences = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0).swapaxes(1, 2)

    def split(start, end):
        return Split(
            np.ascontiguousarray(sequences[start - WINDOW + 1:end - WINDOW + 1]),
            y[start:end],
            y_raw[start:end],
            x_raw[start:end],
        )

    return GasTurbine(
        split(WINDOW - 1, train_stop), split(train_stop, validation_stop),
        split(validation_stop, len(frame)), x_scaler, y_scaler,
    )
