"""Causal sequences for chronologically sliced observation streams."""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from dcra.data.gas_turbine import WINDOW


@dataclass(frozen=True)
class SequenceSplit:
    sequences: np.ndarray
    y_scaled: np.ndarray
    y_raw: np.ndarray
    clock: np.ndarray | None = None
    switch: np.ndarray | None = None


@dataclass(frozen=True)
class SequenceData:
    train: SequenceSplit
    validation: SequenceSplit | None
    test: SequenceSplit | None
    x_scaler: StandardScaler
    y_scaler: StandardScaler


def chronological_sequences(x, y, train_stop, validation_stop, *, hours=None, switch=None):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Chronological data contains nonfinite observations")
    x_scaler = StandardScaler().fit(x[:train_stop])
    y_scaler = StandardScaler().fit(y[:train_stop, None])
    x_scaled = x_scaler.transform(x).astype(np.float32)
    y_scaled = y_scaler.transform(y[:, None]).ravel().astype(np.float32)

    positions = np.arange(len(y)) if hours is None else hours - hours[0]
    regular_grid = np.arange(positions[-1] + 1)
    # Missing Mining hours carry the last available features and have no target.
    observed_at = np.searchsorted(positions, regular_grid, side="right") - 1
    grid = x_scaled[observed_at]
    windows = np.lib.stride_tricks.sliding_window_view(grid, WINDOW, axis=0).swapaxes(1, 2)

    def split(start, stop):
        selected = np.arange(start, stop)
        selected = selected[positions[selected] >= WINDOW - 1]
        return SequenceSplit(windows[positions[selected] - WINDOW + 1], y_scaled[selected], y[selected],
                             None if hours is None else hours[selected], None if switch is None else switch[selected])

    return SequenceData(
        split(0, train_stop), split(train_stop, validation_stop) if validation_stop > train_stop else None,
        split(validation_stop, len(y)) if validation_stop < len(y) else None, x_scaler, y_scaler,
    )
