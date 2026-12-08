"""Prequential replay on regular and irregular clocks."""
from time import perf_counter_ns

import numpy as np
from dcra.evaluation.metrics import summarize


def due_limits(n, tau, clock=None):
    if tau < 1:
        raise ValueError("An integer delay of at least one clock unit is required")
    now = np.arange(n) if clock is None else np.asarray(clock)
    if now.shape != (n,) or np.any(np.diff(now) <= 0):
        raise ValueError("The observation clock must be strictly increasing")
    return now, np.searchsorted(now, now - tau, side="left"), np.searchsorted(now, now - tau, side="right")


def evaluate_stream(model, sequences, y_raw, y_scaled, *, tau, y_scaler, synchronize=None, clock=None):
    """Predict at t, record its error, then deliver the label at t - tau."""
    if tau < 1 or len(sequences) != len(y_raw) or len(y_raw) != len(y_scaled):
        raise ValueError("Expected positive delay and aligned stream inputs and labels")
    mean, scale = float(y_scaler.mean_[0]), float(y_scaler.scale_[0])
    predictions = np.empty(len(y_raw), dtype=np.float64)
    squared_error = np.empty_like(predictions)
    elapsed_ns = 0
    released = 0
    if clock is not None:
        clock = np.asarray(clock)
        if clock.shape != y_raw.shape or not (np.diff(clock) > 0).all():
            raise ValueError("The observation clock must be strictly increasing and aligned to targets")

    def release(history):
        start = perf_counter_ns()
        model.on_label_arrive(history, sequences[history], float(y_scaled[history]))
        if synchronize is not None:
            synchronize()
        return perf_counter_ns() - start

    for t, x in enumerate(sequences):
        if clock is not None:
            cutoff = clock[t] - tau
            while released < t and clock[released] < cutoff:
                elapsed_ns += release(released)
                released += 1
        start = perf_counter_ns()
        prediction = model.predict_step(x, t)
        elapsed_ns += perf_counter_ns() - start
        raw_prediction = float(prediction) * scale + mean
        predictions[t] = raw_prediction
        squared_error[t] = (raw_prediction - y_raw[t]) ** 2

        if clock is None:
            if t >= tau:
                elapsed_ns += release(t - tau)
        elif released < t and clock[released] == cutoff:
            elapsed_ns += release(released)
            released += 1

    if not np.isfinite(predictions).all() or not np.isfinite(squared_error).all():
        raise ValueError("Stream returned nonfinite predictions or errors")
    return predictions, squared_error, elapsed_ns / (len(y_raw) * 1e6)
