"""Hourly flotation sequences with causal features and an end-of-hour target proxy."""

import numpy as np
import pandas as pd

from dcra.data.sequences import chronological_sequences


TARGET = "%_Silica_Concentrate"
EXCLUDED = {"date", TARGET, "%_Iron_Concentrate"}


def load_mining(path):
    frame = pd.read_parquet(path)
    features = [name for name in frame if name not in EXCLUDED]
    if len(features) != 21 or not EXCLUDED.issubset(frame.columns):
        raise ValueError("Unexpected Mining Parquet schema")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if not frame["date"].eq(frame["date"].dt.floor("h")).all():
        raise ValueError("Expected timestamps rounded to an hour")
    grouped = frame.groupby("date", sort=True)
    x = grouped[features].mean()
    y = grouped[TARGET].last().reindex(x.index)
    training_stop, validation_stop = int(len(x) * 0.40), int(len(x) * 0.55)
    if len(x) != 4097:
        raise ValueError(f"Expected 4,097 hourly observations, got {len(x)}")
    hours = x.index.to_numpy().astype("datetime64[h]").astype(np.int64)
    data = chronological_sequences(x.to_numpy(dtype=np.float64), y.to_numpy(dtype=np.float64),
                                   training_stop, validation_stop, hours=hours)

    # Statistics use only rows within the completed hour; slope is units/hour.
    positions = grouped.cumcount().to_numpy(dtype=np.float64)
    centered = positions - pd.Series(positions).groupby(frame["date"], sort=False).transform("mean").to_numpy()
    covariance = frame[features].mul(centered, axis=0).groupby(frame["date"], sort=True).sum()
    variance = pd.Series(centered ** 2).groupby(frame["date"], sort=True).sum()
    slope = covariance.div(variance.replace(0, np.nan), axis=0).fillna(0) * 180
    stats = pd.concat({"std": grouped[features].std(ddof=0), "slope_per_hour": slope}, axis=1)
    stats.columns = [f"{metric}__{feature}" for metric, feature in stats.columns]
    metadata = {"features": features, "split_observed_hours": [training_stop, validation_stop - training_stop, len(x) - validation_stop],
                "train_scored_windows": len(data.train.y_raw), "missing_hours": int(hours[-1] - hours[0] + 1 - len(hours)),
                "target": "Last recorded within-hour silica value, used as an hourly laboratory proxy",
                "availability": "Features and the target's time origin are at the end of the recorded hour. Missing-hour X is forward-filled for windows only."}
    return data, metadata, stats.reset_index()
