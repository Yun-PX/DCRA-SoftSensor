"""Calibrate trajectory hedge scalars and evaluate one task/delay stream."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter_ns


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import gpu_worker, save_json
from dcra.reproduction.prepare_gate import TASKS, schedule


RESULTS = OUTPUT_ROOT / "trajectory_hedge"
RESIDUAL_FOLDS_DIR = OUTPUT_ROOT / "residual_folds"
TRAJECTORY_GATE_DIR = OUTPUT_ROOT / "trajectory_gate"
REFERENCES = ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_RLS", "Static_PerTau")
LATENCY_STEPS = 1536


def read_settings(key):
    return json.loads((RESULTS / f"calibrated_{key}.json").read_text(encoding="utf-8"))


def normalization(key):
    import numpy as np
    import pandas as pd
    from dcra.data.gas_turbine import FEATURES

    if key.startswith("gas_"):
        source = DATA / "raw/gas_turbine"
        values = np.concatenate([pd.read_csv(source / f"gt_{year}.csv", usecols=list(FEATURES)).loc[:, list(FEATURES)]
                                 .to_numpy(dtype=np.float64) for year in (2011, 2012)])
    else:
        setup = json.loads((RESIDUAL_FOLDS_DIR / f"setup_{key}.json").read_text(encoding="utf-8"))
        with np.load(RESIDUAL_FOLDS_DIR / f"observations_{key}.npz") as source:
            values = source["bridge"][:setup["data"]["split_rows"][0]]
    mean, std = values.mean(0), values.std(0)
    std[std == 0] = 1.
    return mean, std


def calibrate(key):
    import numpy as np

    from dcra.methods._trajectory_hedge import GRID, UNIVERSAL, RLS_DEFAULTS, SENSITIVITY, replay

    setup = json.loads((RESIDUAL_FOLDS_DIR / f"setup_{key}.json").read_text(encoding="utf-8"))
    mean, std = normalization(key)
    with np.load(RESIDUAL_FOLDS_DIR / f"residual_banks_{key}.npz") as source:
        h = source["h_validation"]
        x = (source["bridge_validation"] - mean) / std
        error = source["error_validation"] / source["scale"]
        clock = source["clock_validation"] if key == "mining" else None
        scale = float(source["scale"])
    results = []
    for tau in setup["delays"]:
        sums = np.zeros(len(GRID))

        def score(t, base, correction, weights, beta, impact, reference):
            sums[:] += (correction - error[t]) ** 2

        replay(lambda t: (h[t], 0.), x, lambda t, base: error[t], tau, GRID, consume=score, clock=clock)
        results.append(sums / len(error) * scale ** 2)
        print(f"{key}: completed all {len(GRID)} validation configurations at tau={tau}", flush=True)
    results = np.asarray(results)
    pooled = results.mean(0)
    chosen = int(pooled.argmin())
    save_json(RESULTS / f"calibrated_{key}.json", {"target": setup["target"], "delays": setup["delays"],
              "data": setup["data"], "validation_rows": len(error), "bridge_train_mean": mean.tolist(),
              "bridge_train_std": std.tolist(), "selected": asdict(GRID[chosen]), "universal": asdict(UNIVERSAL),
              "macro": {"rls_forgetting_and_ridge": RLS_DEFAULTS, "loc_beta": .35, "sensitivity": SENSITIVITY.tolist(),
                        "intercept_ratio": .05, "variance_initialization": "Seeded by the first released frozen residual squared."},
              "grid": [{**asdict(params), "validation_mse_mean": float(total), "validation_mse_by_tau": by_tau.tolist()}
                       for params, total, by_tau in zip(GRID, pooled, results.T)]})
    print(f"{key}: {GRID[chosen]}, validation MSE={pooled[chosen]:.9g}", flush=True)


def _reference_rows(key, tau):
    references = json.loads((TRAJECTORY_GATE_DIR / "trajectory_gate_summary.json").read_text(encoding="utf-8"))["metrics"]
    matched = {row["method"]: row for row in references if row["task"] == key and row["tau"] == tau}
    return [matched[method] for method in REFERENCES]


def evaluate(key, tau, device):
    import numpy as np
    import torch

    from dcra.data.preprocess import task_for, test_data
    from dcra.backbones.gru import load_base
    from dcra.methods.baselines.ridge import DelayedRidge
    from dcra.methods._trajectory_gate import GraphBackbone
    from dcra.methods._trajectory_hedge import EXPERTS, Parameters, configurations, replay
    from dcra.data.stream import summarize

    task = task_for(key)
    setup = read_settings(key)
    test, scaler, x, clock, switch = test_data(task)
    base, _ = load_base(task.checkpoint, task.target, device)
    x = (x - setup["bridge_train_mean"]) / setup["bridge_train_std"]
    scale, mean = float(scaler.scale_[0]), float(scaler.mean_[0])
    backbone = GraphBackbone(base, torch.from_numpy(test.sequences).to(device))
    params = configurations(Parameters(**setup["selected"]))
    methods = list(params)
    source = tuple(params.values())
    index = methods.index("TrajHedge_MS")
    n = len(test.y_raw)
    frozen = np.empty(n)
    frozen_errors = np.empty(n)
    prediction = np.empty((n, len(methods)))
    errors = np.empty_like(prediction)
    weights_sum = np.zeros((len(methods), len(EXPERTS)))
    beta_sum = np.zeros(len(methods))
    trace = key == "tep_selected"
    reference = None
    if trace:
        weights_trace = np.empty((n, len(EXPERTS) + 1))

    def delayed_error(t, baseline):
        return float(test.y_scaled[t]) - baseline

    def score(t, baseline, correction, weights, beta, impact, rls_estimate):
        truth = test.y_raw[t]
        frozen[t] = baseline * scale + mean
        frozen_errors[t] = (frozen[t] - truth) ** 2
        prediction[t] = (baseline + correction) * scale + mean
        errors[t] = (prediction[t] - truth) ** 2
        weights_sum[:] += weights
        beta_sum[:] += beta
        if trace:
            weights_trace[t, :len(EXPERTS)] = weights[index]
            weights_trace[t, -1] = beta[index]

    replay(backbone, x, delayed_error, tau, source, consume=score, clock=clock, reference=reference)
    frozen_stats, frozen_windows = summarize(test.y_raw, frozen, frozen_errors, 0.)
    historical = _reference_rows(key, tau)
    if not np.isclose(frozen_stats["rmse"], historical[0]["rmse"], rtol=1e-5):
        raise RuntimeError("Frozen replication failed")
    if not np.isfinite(errors).all() or not np.allclose(weights_sum.sum(1), n):
        raise FloatingPointError("Nonfinite scores or invalid macro weights")
    post = None
    transitions = np.flatnonzero(switch) if switch is not None else np.empty(0, dtype=np.int64)
    if switch is not None:
        post = np.zeros(n, dtype=bool)
        for event in transitions:
            post[event:event + tau] = True

    fields = {"task": key, "dataset": task.dataset, "target": task.target, "tau": tau, "test_rows": n,
              "delay_minutes": tau * setup["data"]["refresh_minutes"]}
    rows = [{**row, **fields, "timing_protocol": "previous gas baselines-3 measured timing"} for row in historical]
    size = min(LATENCY_STEPS, n)
    timing_clock = None if clock is None else clock[:size]

    def timing_score(t, baseline, correction, weights, beta, impact, ref):
        _ = (baseline + correction[0]) * scale + mean

    for j, (method, config) in enumerate(params.items()):
        start = perf_counter_ns()
        replay(backbone, x[:size], delayed_error, tau, (config,), consume=timing_score, clock=timing_clock)
        latency = (perf_counter_ns() - start) / (size * 1e6)
        metrics, _ = summarize(test.y_raw, prediction[:, j], errors[:, j], latency, frozen_windows)
        rows.append({**fields, "method": method, **metrics, **asdict(config), "beta_micro_mean": float(beta_sum[j] / n),
                     "post_switch_rmse": float(np.sqrt(errors[post, j].mean())) if post is not None else None,
                     "post_switch_rows": int(post.sum()) if post is not None else None, "latency_sample_steps": size,
                     "timing_protocol": "independent single-method CUDA Graph backbone and CPU replay on first 1536 test steps",
                     **{f"alpha_{name}": float(mass / n) for name, mass in zip(EXPERTS, weights_sum[j])}})
        print(f"{key} tau={tau} {method}: RMSE={metrics['rmse']:.8f}, ms={latency:.4f}, beta={beta_sum[j] / n:.5f}", flush=True)

    switch_stats = None
    if trace:
        if len(transitions) != 131 or transitions[0] == 0:
            raise RuntimeError("Expected 131 TEP-34 switches with observable pre-switch context")
        before = np.stack([weights_trace[max(0, t - tau):t].mean(0) for t in transitions]).mean(0)
        after = np.stack([weights_trace[t:t + tau].mean(0) for t in transitions]).mean(0)
        switch_stats = {"events": len(transitions), "tau": tau, "columns": [*EXPERTS, "beta_micro"],
                        "pre": before.tolist(), "post": after.tolist(), "change": (after - before).tolist()}
        print(f"TEP-34 switch statistics at tau={tau}: {switch_stats}", flush=True)
    save_json(RESULTS / f"evaluated_{key}_{tau}.json", {"metrics": rows, "switch_stats": switch_stats})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "calibrate-all", "evaluate"))
    parser.add_argument("key", choices=TASKS, nargs="?")
    parser.add_argument("tau", type=int, nargs="?")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.action == "calibrate-all":
        schedule([(["calibrate", key], f"calibrated_{key}") for key in TASKS if not (RESULTS / f"calibrated_{key}.json").exists()],
                 range(len(TASKS)), Path(__file__).resolve(), output_dir=RESULTS)
    elif args.action == "calibrate":
        calibrate(args.key)
    else:
        evaluate(args.key, args.tau, gpu_worker(f"evaluate {args.key} {args.tau}"))


if __name__ == "__main__":
    main()
