"""Observations, chronological folds, and base checkpoints for residual folds."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dcra.reproduction.select_tep_target import refresh_rows
from dcra.data.gas_turbine import ANNUAL_ROWS, load_gas_turbine
from dcra.data.mining import EXCLUDED, TARGET as MINING_TARGET
from dcra.data.sequences import chronological_sequences
from dcra.data.tep import FEATURES as TEP_FEATURES
from dcra.backbones.gru import load_base, train_base


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
RESULTS = OUTPUT_ROOT / "residual_folds"
INITIAL_FITS_DIR = OUTPUT_ROOT / "initial_fits"
GAS_BASELINES_DIR = OUTPUT_ROOT / "gas_baselines"
TASKS = ("gas_nox", "gas_co", "mining", "tep_e", "tep_selected")


@dataclass(frozen=True)
class Task:
    key: str
    dataset: str
    target: str
    delays: tuple
    checkpoint: Path


def task_for(key):
    if key.startswith("gas_"):
        target = key.removeprefix("gas_")
        return Task(key, "gas", target.upper(), (1, 6, 12, 24, 48), (CHECKPOINTS / "gas_baselines") / f"base_gru_{target}.pt")
    if key == "mining":
        return Task(key, "mining", MINING_TARGET, (1, 3, 6, 12), (CHECKPOINTS / "initial_fits") / "base_gru_mining.pt")
    if key == "tep_e":
        return Task(key, "tep", "XMEAS(38)", (1, 4, 8, 16, 32), (CHECKPOINTS / "initial_fits") / "base_gru_tep_e.pt")
    if key == "tep_selected":
        return Task(key, "tep", "XMEAS(34)", (1, 4, 8, 16, 32), (CHECKPOINTS / "residual_folds") / "base_gru_tep_selected.pt")
    raise ValueError(f"Unknown residual folds task: {key}")


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def mining_observations():
    frame = pd.read_parquet(DATA / "processed/mining_clean.parquet")
    features = [name for name in frame if name not in EXCLUDED]
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    grouped = frame.groupby("date", sort=True)
    means = grouped[features].mean()
    targets = grouped[MINING_TARGET].last().reindex(means.index)
    if len(means) != 4097 or len(features) != 21:
        raise ValueError("initial fits Mining schema or hourly count changed")
    extracted = pd.read_parquet(INITIAL_FITS_DIR / "mining_hourly_trajectory_stats.parquet").set_index("date")
    if not extracted.index.equals(means.index):
        raise ValueError("Mining sub-hour features are not aligned to the completed hours")
    ranges = grouped[features].max() - grouped[features].min()
    bridge = np.column_stack((means, extracted, ranges))
    return {"x": means.to_numpy(dtype=np.float64), "y": targets.to_numpy(dtype=np.float64), "bridge": bridge,
            "clock": means.index.to_numpy().astype("datetime64[h]").astype(np.int64),
            "switch": np.empty(0, dtype=bool), "refresh_minutes": np.array(60),
            "features": np.array(features), "bridge_features": np.array([*features, *extracted.columns, *(f"range__{c}" for c in features)])}


def tep_observations(target):
    frame = pd.read_parquet(DATA / "raw/tep/python_data_1year.parquet",
                            columns=["timestamp", "STATUS", *TEP_FEATURES, target])
    timestamps = pd.to_datetime(frame["timestamp"], errors="raise").to_numpy()
    if len(frame) != 175200 or not (np.diff(timestamps) == np.timedelta64(3, "m")).all():
        raise ValueError("Unexpected TEP source cadence")
    y = frame[target].to_numpy(dtype=np.float64)
    rows, minutes = refresh_rows(y)
    x = frame.iloc[rows].loc[:, list(TEP_FEATURES)].to_numpy(dtype=np.float64)
    status = frame["STATUS"].to_numpy()[rows]
    features = np.array(TEP_FEATURES)
    return {"x": x, "y": y[rows], "bridge": x, "clock": np.empty(0, dtype=np.int64), "status": status,
            "switch": np.r_[False, status[1:] != status[:-1]], "refresh_minutes": np.array(minutes),
            "features": features, "bridge_features": features}


def cut_points(n):
    return int(n * .4), int(n * .55)


def optional(array):
    return array if array.size else None


def embed(model, split, scaler, device):
    with torch.no_grad():
        x = torch.from_numpy(split.sequences).to(device)
        h = torch.cat([model.encode(batch) for batch in x.split(256)])
        y_base = model.head(h).squeeze(-1).cpu().numpy().astype(np.float64) * scaler.scale_[0] + scaler.mean_[0]
    return h.cpu().numpy(), split.y_raw - y_base


def gas_folds(task):
    target = task.target.lower()
    train_raw = DATA / "raw/gas_turbine"
    y_2011 = pd.read_csv(train_raw / "gt_2011.csv", usecols=[task.target])[task.target].to_numpy()
    y_2012 = pd.read_csv(train_raw / "gt_2012.csv", usecols=[task.target])[task.target].to_numpy()
    assert len(y_2011) == ANNUAL_ROWS[2011] and len(y_2012) == ANNUAL_ROWS[2012]
    y_scale = float(np.concatenate((y_2011, y_2012)).std())
    with np.load(INITIAL_FITS_DIR / f"oof_{target}.npz") as raw:
        return {"scale": np.array(y_scale), "bridge_scale": raw["x_scale"],
                "train_fold_scale": np.array(y_2011.std()), "validation_fold_scale": np.array(y_scale),
                **{f"{key}_{name}": value for name in ("train", "validation") for key, value in {
                    "h": raw[f"h_{name}"], "bridge": raw[f"x_raw_{name}"],
                    "error": raw[f"y_true_{name}"] - raw[f"y_base_{name}"],
                    "clock": np.arange(len(raw[f"h_{name}"])),
                }.items()}}


def prepare_folds(task, device):
    if task.dataset == "gas":
        return gas_folds(task), {"split_rows": [15039, 3576, 18118], "refresh_minutes": 60,
                                  "fold_train_rows": 7628, "fold_validation_rows": 3576, "bridge_width": 9}
    observations = mining_observations() if task.dataset == "mining" else tep_observations(task.target)
    x, y, bridge = (observations[key] for key in ("x", "y", "bridge"))
    hours = optional(observations["clock"])
    train_stop, val_stop = cut_points(len(y))
    fold_stop = int(.6 * train_stop)
    full_training = chronological_sequences(x[:val_stop], y[:val_stop], train_stop, val_stop,
                                            hours=None if hours is None else hours[:val_stop])
    fold_training = chronological_sequences(x[:train_stop], y[:train_stop], fold_stop, train_stop,
                                            hours=None if hours is None else hours[:train_stop])
    if not task.checkpoint.exists():
        train_base(full_training, task.target, task.checkpoint, device)
    fold_checkpoint = (CHECKPOINTS / "residual_folds") / f"residual_folds_fold1_{task.key}.pt"
    if not fold_checkpoint.exists():
        inner_path = (CHECKPOINTS / "residual_folds") / f"residual_folds_inner_{task.key}.pt"
        inner = chronological_sequences(x[:fold_stop], y[:fold_stop], int(.8 * fold_stop), fold_stop,
                                        hours=None if hours is None else hours[:fold_stop])
        train_base(inner, task.target, inner_path, device)
        _, inner_info = load_base(inner_path, task.target, device)
        train_base(fold_training, task.target, fold_checkpoint, device, fixed_epochs=inner_info["epoch"])
    fold_base, _ = load_base(fold_checkpoint, task.target, device)
    full_base, info = load_base(task.checkpoint, task.target, device)
    folds = {"scale": np.array(full_training.y_scaler.scale_[0]),
             "bridge_scale": np.std(bridge[:fold_stop], axis=0),
             "train_fold_scale": np.array(fold_training.y_scaler.scale_[0]),
             "validation_fold_scale": np.array(full_training.y_scaler.scale_[0])}
    folds["bridge_scale"][folds["bridge_scale"] == 0] = 1
    for name, backbone, data, start, stop in (("train", fold_base, fold_training, fold_stop, train_stop),
                                              ("validation", full_base, full_training, train_stop, val_stop)):
        hidden, error = embed(backbone, data.validation, data.y_scaler, device)
        folds.update({f"h_{name}": hidden, f"error_{name}": error, f"bridge_{name}": bridge[start:stop],
                      f"clock_{name}": np.arange(stop - start) if hours is None else hours[start:stop]})
    save_npz(RESULTS / f"observations_{task.key}.npz", **observations)
    counts = {"split_rows": [train_stop, val_stop - train_stop, len(y) - val_stop],
              "fold_train_rows": train_stop - fold_stop, "fold_validation_rows": val_stop - train_stop,
              "refresh_minutes": int(observations["refresh_minutes"]), "bridge_width": bridge.shape[1],
              "base_features": observations["features"].tolist(), "bridge_features": observations["bridge_features"].tolist(),
              "base_training": info}
    if task.dataset == "tep":
        status = observations["status"]
        counts["status_switches"] = [int(np.count_nonzero(np.diff(status[lo:hi])))
                                     for lo, hi in ((0, train_stop), (train_stop, val_stop), (val_stop, len(y)))]
    return folds, counts


def test_data(task):
    if task.dataset == "gas":
        data = load_gas_turbine(DATA / "raw/gas_turbine", task.target)
        return data.test, data.y_scaler, data.test.x_raw, None, None
    with np.load(RESULTS / f"observations_{task.key}.npz") as observations:
        x, y, bridge = (observations[key] for key in ("x", "y", "bridge"))
        clock, switch = (optional(observations[key]) for key in ("clock", "switch"))
    train_stop, validation_stop = cut_points(len(y))
    data = chronological_sequences(x, y, train_stop, validation_stop, hours=clock, switch=switch)
    return data.test, data.y_scaler, bridge[validation_stop:], data.test.clock, data.test.switch


def reference_rows(task):
    if task.dataset == "gas":
        rows = json.loads((GAS_BASELINES_DIR / "gas_baselines_summary.json").read_text(encoding="utf-8"))["metrics"]
        return [row for row in rows if row["target"] == task.target]
    if task.key in ("mining", "tep_e"):
        return json.loads((INITIAL_FITS_DIR / "mining_tep_gas_baselines.json").read_text(encoding="utf-8"))[task.key]["metrics"]
    return []
