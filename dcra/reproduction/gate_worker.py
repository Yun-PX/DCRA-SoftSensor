"""Fit one trajectory gate gate or evaluate all gate variants on one causal stream."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import gpu_worker, save_json
from dcra.reproduction.prepare_gate import RESULTS, RESIDUAL_FOLDS_DIR, TASKS


STATIC_METHODS = ("Static_PerTau",)
REFERENCES = ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_RLS")


def prepared(key):
    return json.loads((RESULTS / f"prepared_{key}.json").read_text(encoding="utf-8"))


def checkpoint(key, method):
    return (CHECKPOINTS / "trajectory_gate") / f"gate_{key}_{method}.pt"


def fit(key, method, device):
    from copy import deepcopy

    import numpy as np
    import torch
    from torch.nn import functional as F

    from dcra.methods._trajectory_gate import VARIANTS, TrajGate

    indexes, columns = VARIANTS[method]
    with np.load(RESULTS / f"oof_multiscale_{key}.npz") as source:
        scale = float(source["y_std"])
        mean, std = source["mean"][list(indexes)], source["std"][list(indexes)]

        def split(name):
            u = source[f"u_{name}"].reshape(-1, 15)[:, indexes]
            values = source[f"bases_{name}"].reshape(-1, 5)[:, columns]
            return tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in (
                np.clip((u - mean) / std, -5., 5.), values, source[f"target_{name}"].ravel(),
            ))

        u_train, values_train, target_train = split("train")
        u_val, values_val, target_val = split("validation")
    torch.manual_seed(42)
    gate = TrajGate(len(indexes), len(columns)).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.003, weight_decay=.001)
    best_error = float("inf")
    best_epoch = 0
    for epoch in range(1, 81):
        gate.train()
        for index in torch.randperm(len(u_train), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            residual = (gate(u_train[index]) * values_train[index]).sum(1)
            F.mse_loss(residual, target_train[index]).backward()
            optimizer.step()
        gate.eval()
        with torch.no_grad():
            loss = F.mse_loss((gate(u_val) * values_val).sum(1), target_val).item()
        if loss < best_error:
            best_error, best_epoch = loss, epoch
            best_state = deepcopy(gate.state_dict())
        if epoch - best_epoch >= 12:
            break
    if not best_epoch:
        raise RuntimeError(f"{key} {method} failed to produce a finite validation MSE")
    path = checkpoint(key, method)
    temporary = path.with_suffix(".tmp")
    params = sum(param.numel() for param in gate.parameters())
    torch.save({"state_dict": best_state, "epoch": best_epoch, "validation_rmse": best_error ** .5 * scale,
                "params": params}, temporary)
    temporary.replace(path)
    print(f"{key} {method} best epoch={best_epoch} validation RMSE={best_error ** .5 * scale:.8f}, params={params}", flush=True)


def get_references(key, tau):
    group = "gas" if key.startswith("gas_") else "mining" if key == "mining" else "tep"
    file = {"gas": "gas_turbine_residual_folds", "mining": "mining_residual_folds", "tep": "tep_residual_folds"}[group]
    rows = json.loads((RESIDUAL_FOLDS_DIR / f"{file}.json").read_text(encoding="utf-8"))["metrics"]
    lookup = {row["method"]: row for row in rows if row["task"] == key and row["tau"] == tau}
    if group == "gas":
        original = OUTPUT_ROOT / "gas_baselines/gas_baselines_summary.json"
        target = key.removeprefix("gas_").upper()
        entries = json.loads(original.read_text(encoding="utf-8"))["metrics"]
        lookup.update({row["method"]: row for row in entries if row["target"] == target and row["tau"] == tau
                       and row["method"] in ("Frozen_GRU", "EWMA_Bias")})
    return {method: lookup[method] for method in REFERENCES}


def relevant_latency(method, latency):
    parts = ["common", "fast"]
    if method != "wo_SlowRLS":
        parts.append("slow")
    # The RMS accumulator is kept in wo_FastLoc and shares the small loc timer.
    parts.append("loc")
    if method != "wo_FastLoc":
        parts.append("anchor")
    if method not in STATIC_METHODS:
        parts.append("diagnostics")
        if method != "wo_TrajShift":
            parts.append("trajectory")
        if method != "wo_Leverage":
            parts.append("lever_fast")
            if method != "wo_SlowRLS":
                parts.append("lever_slow")
    return sum(latency[name] for name in parts)


def evaluate(key, tau, device):
    import numpy as np
    import torch

    from dcra.data.preprocess import task_for, test_data
    from dcra.backbones.gru import load_base
    from dcra.methods.baselines.ridge import DelayedRidge
    from dcra.methods._trajectory_gate import BASES, VARIANTS, GraphBackbone, GraphGate, TrajGate, replay
    from dcra.data.stream import summarize

    task = task_for(key)
    info = prepared(key)
    test, scaler, raw_bridge, clock, switch = test_data(task)
    base, _ = load_base(task.checkpoint, task.target, device)
    seq = torch.from_numpy(test.sequences).to(device)
    backbone = GraphBackbone(base, seq)
    models = {}
    checkpoints = {}
    with np.load(RESULTS / f"oof_multiscale_{key}.npz") as archive:
        bridge = (raw_bridge - archive["bridge_mean"]) / archive["bridge_std"]
        scale = float(archive["y_std"])
        if not np.isclose(scale, scaler.scale_[0]):
            raise ValueError("OOF and test residual scales disagree")
        for method, (indexes, columns) in VARIANTS.items():
            model = TrajGate(len(indexes), len(columns)).to(device)
            state = torch.load(checkpoint(key, method), weights_only=True, map_location=device)
            model.load_state_dict(state["state_dict"])
            model.eval().requires_grad_(False)
            models[method] = (GraphGate(model, indexes, archive["mean"], archive["std"], device), np.asarray(columns))
            checkpoints[method] = {name: state[name] for name in ("epoch", "params", "validation_rmse")}

    base_mean = float(scaler.mean_[0])
    statics = {name: np.array(weights) for name, weights in zip(STATIC_METHODS,
               (info["static_per_tau"][str(tau)],))}
    count = len(test.y_raw)
    methods = [*models, *statics]
    predictions = {method: np.empty(count) for method in methods}
    errors = {method: np.empty(count) for method in methods}
    frozen = np.empty(count)
    frozen_error = np.empty(count)
    dynamic_ns = dict.fromkeys(methods, 0)
    weights_sum = {method: np.zeros(5) for method in methods}

    diagnostic = key == "tep_selected" and tau == 16
    reference = None
    if diagnostic:
        setup = json.loads((RESIDUAL_FOLDS_DIR / f"setup_{key}.json").read_text(encoding="utf-8"))["rls_selected"]
        reference = DelayedRidge(setup["forgetting"], setup["ridge"])
        case_u = np.empty((count, 2), dtype=np.float32)
        case_weights = np.empty((count, 5), dtype=np.float32)
        case_reference_error = np.empty(count)

    def record(t, u, values, baseline, diagnostic_prediction):
        y = test.y_raw[t]
        frozen[t] = baseline * scale + base_mean
        frozen_error[t] = (frozen[t] - y) ** 2
        for method, (model, columns) in models.items():
            start = perf_counter_ns()
            weights = model(u)
            forecast = (baseline + values[columns] @ weights) * scale + base_mean
            dynamic_ns[method] += perf_counter_ns() - start
            predictions[method][t] = forecast
            errors[method][t] = (forecast - y) ** 2
            weights_sum[method][columns] += weights
            if diagnostic and method == "TrajGate_MS":
                case_weights[t] = weights
        for method, weights in statics.items():
            start = perf_counter_ns()
            forecast = (baseline + values @ weights) * scale + base_mean
            dynamic_ns[method] += perf_counter_ns() - start
            predictions[method][t] = forecast
            errors[method][t] = (forecast - y) ** 2
            weights_sum[method] += weights
        if diagnostic:
            case_u[t] = u[2], np.expm1(u[9])
            case_reference_error[t] = diagnostic_prediction * scale + base_mean - y

    shared_ms = replay(backbone, bridge, lambda t, base: float(test.y_scaled[t]) - base, count, tau,
                       clock=clock, consume=record, reference=reference)
    frozen_metrics, frozen_windows = summarize(test.y_raw, frozen, frozen_error, 0.)
    comparisons = get_references(key, tau)
    if not np.isclose(frozen_metrics["rmse"], comparisons["Frozen_GRU"]["rmse"], rtol=1e-5):
        raise RuntimeError(f"Frozen replication mismatch for {key}, tau={tau}")
    post = None
    if switch is not None:
        post = np.zeros(count, dtype=bool)
        for event in np.flatnonzero(switch):
            post[event:event + tau] = True

    fields = {"task": key, "dataset": task.dataset, "target": task.target, "tau": tau, "test_rows": count,
              "delay_minutes": tau * info["data"]["refresh_minutes"]}
    result = [{**row, **fields, "timing_protocol": "existing gas baselines-2 measured timing"} for row in comparisons.values()]
    for method in methods:
        if not np.isfinite(errors[method]).all() or not np.isclose(weights_sum[method].sum(), count, rtol=1e-6):
            raise FloatingPointError(f"Invalid {method} scores or simplex weights")
        latency = relevant_latency(method, shared_ms) + dynamic_ns[method] / (count * 1e6)
        metrics, _ = summarize(test.y_raw, predictions[method], errors[method], latency, frozen_windows)
        result.append({**fields, "method": method, **metrics, **checkpoints.get(method, {}),
                       "timing_protocol": "per-step measured backbone, relevant bases/diagnostics, and actual gate inference",
                       "post_switch_rmse": float(np.sqrt(errors[method][post].mean())) if post is not None else None,
                       "post_switch_rows": int(post.sum()) if post is not None else None,
                       **{f"alpha_{name}": float(value / count) for name, value in zip(BASES, weights_sum[method])}})
        print(f"{key} tau={tau} {method} RMSE={metrics['rmse']:.8f} ms={latency:.4f}", flush=True)

    if diagnostic:
        ts = np.flatnonzero(switch)
        if not np.isclose(np.sqrt(np.mean(case_reference_error ** 2)), comparisons["Delayed_RLS"]["rmse"], rtol=1e-5):
            raise RuntimeError("Case-study RLS failed to replicate residual folds")
        index = int(np.argmin(ts[2:] - ts[:-2]))
        left = max(int(ts[index]) - 3 * tau, int(ts[index - 1]) + 1 if index else 0)
        right = min(int(ts[index + 2]) + 1 + 3 * tau, int(ts[index + 3]) if index + 3 < len(ts) else count)
        window = slice(left, right)
        pre = np.zeros(count, dtype=bool)
        for event in ts:
            pre[max(0, event - tau):event] = True
        with np.load(RESIDUAL_FOLDS_DIR / f"observations_{key}.npz") as observations:
            status = observations["status"][-count:]
        save_json(RESULTS / "tep34_switch_gate_case.json", {"tau": tau, "test_start_index": left,
                  "selection": "Shortest span of three consecutive STATUS transitions, with neighboring-context padding",
                  "event_indices": ts[index:index + 3].tolist(), "status": status[window].tolist(),
                  "sensor_shift": case_u[window, 0].tolist(), "fast_leverage": case_u[window, 1].tolist(),
                  "weights": case_weights[window].tolist(), "absolute_rls_error": np.abs(case_reference_error[window]).tolist(),
                  "absolute_trajgate_error": np.sqrt(errors["TrajGate_MS"][window]).tolist(),
                  "mean_alpha_all_switches_pre": case_weights[pre].mean(0).tolist(),
                  "mean_alpha_all_switches_post": case_weights[post].mean(0).tolist()})
    save_json(RESULTS / f"evaluated_{key}_{tau}.json", {"metrics": result, "shared_component_ms": shared_ms})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate"))
    parser.add_argument("key", choices=TASKS)
    parser.add_argument("setting")
    args = parser.parse_args()
    device = gpu_worker(f"{args.action} {args.key} {args.setting}")
    if args.action == "fit":
        fit(args.key, args.setting, device)
    else:
        evaluate(args.key, int(args.setting), device)


if __name__ == "__main__":
    main()
