"""Fit and evaluate the benchmark backbone-transfer experiment."""

import argparse
import json
from pathlib import Path
import sys

import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY

from dcra.backbones.tcn import TCN
from dcra.backbones.itransformer import InvertedTransformer
from dcra.backbones.lgbm import window_summary

from dcra.reproduction.io import gpu_worker, save_json
from dcra.reproduction.prepare_gate import schedule

RESULTS = OUTPUT_ROOT / "benchmark"
TASKS = ("tep_selected", "gas_nox", "gas_co")
BACKBONES = ("iTransformer", "1D-TCN", "LightGBM")


def name(key, backbone):
    return f"{key}_{backbone}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_data(key):
    import numpy as np

    from dcra.data.gas_turbine import load_gas_turbine
    from dcra.data.sequences import chronological_sequences
    from dcra.data.preprocess import RESULTS as RESIDUAL_FOLDS_DIR, cut_points, task_for

    task = task_for(key)
    if task.dataset == "gas":
        data = load_gas_turbine(DATA / "raw/gas_turbine", task.target)
        return task, data, data.validation.x_raw, data.test.x_raw, None
    with np.load(RESIDUAL_FOLDS_DIR / f"observations_{key}.npz") as obs:
        x, y, switch = (obs[k] for k in ("x", "y", "switch"))
    a, b = cut_points(len(y))
    data = chronological_sequences(x, y, a, b, switch=switch)
    return task, data, x[a:b], x[b:], data.test.switch






def fit(key, backbone, device):
    import numpy as np
    import torch

    from dcra.reproduction.comparator_worker import embed
    from dcra.data.preprocess import save_npz
    from dcra.backbones.gru import train_base

    task, data, _, _, _ = load_data(key)
    prefix = name(key, backbone)
    if backbone == "LightGBM":
        import lightgbm as lgb
        from sklearn.preprocessing import StandardScaler

        train, val, test = (window_summary(split.sequences) for split in (data.train, data.validation, data.test))
        tree = lgb.LGBMRegressor(n_estimators=1200, learning_rate=.035, num_leaves=31, min_child_samples=30,
                                subsample=.9, subsample_freq=1, colsample_bytree=.9, random_state=42,
                                n_jobs=4, verbosity=-1)
        tree.fit(train, data.train.y_scaled, eval_set=[(val, data.validation.y_scaled)], eval_metric="l2",
                 callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(50)])
        temporary = CHECKPOINTS / "benchmark" / f"{prefix}.tmp"
        tree.booster_.save_model(str(temporary))
        temporary.replace(CHECKPOINTS / "benchmark" / f"{prefix}.txt")
        # Use standardized current values and means; all four summaries feed the tree.
        width = data.train.sequences.shape[-1] * 2
        scaler = StandardScaler().fit(train[:, :width])
        pairs = [(scaler.transform(x[:, :width]).astype(np.float32),
                  tree.predict(x, num_threads=4).astype(np.float64)) for x in (val, test)]
        meta = {"best_iteration": tree.best_iteration_, "validation_mse_scaled": float(tree.best_score_["valid_0"]["l2"]),
                "tree_input_width": train.shape[1], "adaptation_width": width}
    else:
        constructor = {"1D-TCN": TCN, "iTransformer": InvertedTransformer}[backbone]
        checkpoint = (CHECKPOINTS / "benchmark") / f"{prefix}.pt"
        if not checkpoint.is_file() or not (RESULTS / f"{prefix}_fit.json").is_file():
            train_base(data, task.target, checkpoint, device, model_factory=constructor)
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
        model = constructor(weights["input_dim"]).to(device)
        model.load_state_dict(weights["model_state_dict"])
        model.eval().requires_grad_(False)
        pairs = [embed(model, torch.from_numpy(split.sequences).to(device)) for split in (data.validation, data.test)]
        meta = {"best_epoch": weights["epoch"], "validation_mse_scaled": weights["validation_mse_scaled"], "adaptation_width": 64}
    arrays = {}
    for section, (hidden, prediction) in zip(("validation", "test"), pairs):
        arrays[f"h_{section}"], arrays[f"base_{section}"] = hidden, prediction
    save_npz(RESULTS / f"{prefix}_features.npz", **arrays)
    save_json(RESULTS / f"{prefix}_fit.json", meta)
    print(f"{prefix}: {meta}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--fit", nargs=2, metavar=("TASK", "BACKBONE"))
    parser.add_argument("--evaluate", nargs=2, metavar=("TASK", "BACKBONE"))
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.fit:
        key, backbone = args.fit
        fit(key, backbone, gpu_worker(f"fit {key} {backbone}"))
        return
    if args.evaluate:
        from dcra.reproduction.benchmark_worker import evaluate_backbone

        key, backbone = args.evaluate
        evaluate_backbone(key, backbone, gpu_worker(f"backbone {key} {backbone}"))
        return
    jobs = [(k, b) for b in BACKBONES for k in TASKS]
    entry = Path(__file__).resolve()
    schedule([(["--fit", k, b], f"fit_{name(k, b)}") for k, b in jobs
              if not (RESULTS / f"{name(k, b)}_fit.json").is_file()
              or not (RESULTS / f"{name(k, b)}_features.npz").is_file()],
             args.gpu_ids, entry, output_dir=RESULTS)
    if not args.fit_only:
        schedule([(["--evaluate", k, b], f"transfer_{name(k, b)}") for k, b in jobs
                  if not (RESULTS / f"transfer_{name(k, b)}.json").is_file()],
                 args.gpu_ids, entry, output_dir=RESULTS)


if __name__ == "__main__":
    main()
