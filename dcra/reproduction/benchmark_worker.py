"""Shared benchmark calibration, GRU replay, and backbone-transfer workers."""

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
from dcra.reproduction.prepare_gate import TASKS
from dcra.reproduction.comparator_worker import embed, head_arrays
from dcra.methods import dcra as bh
from dcra.methods.baselines import ridge as ridge
from dcra.methods.baselines import otsf_tta as sota
from dcra.methods.baselines import _online_adapters as v2

import numpy as np
from scipy.signal import lfilter
import torch


RESULTS = OUTPUT_ROOT / "benchmark"
RESIDUAL_FOLDS_DIR = OUTPUT_ROOT / "residual_folds"
COMPARATOR_FITS_DIR = OUTPUT_ROOT / "comparator_fits"


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def old_setup(key):
    return get(COMPARATOR_FITS_DIR / f"calibrated_{key}.json")


def normalize(x, settings):
    return (x - settings["bridge_train_mean"]) / settings["bridge_train_std"]


def load_gru(key, device):
    from dcra.data.preprocess import task_for
    from dcra.backbones.gru import load_base

    task = task_for(key)
    model, _ = load_base(task.checkpoint, task.target, device)
    head, bias = head_arrays(model)
    adapter = sota.OffsetNetwork("ADAPT_Z").eval()
    adapter.load_state_dict(torch.load((CHECKPOINTS / "comparator_fits") / f"ADAPT_Z_{key}.pt", map_location="cpu", weights_only=True))
    return task, model, head, bias, adapter


def calibrate(key, device):
    task, _, head, bias, adapter = load_gru(key, device)
    previous = old_setup(key)
    with np.load(RESIDUAL_FOLDS_DIR / f"residual_banks_{key}.npz") as bank:
        hidden = bank["h_validation"]
        base = (hidden @ head + bias).astype(np.float64)
        error = bank["error_validation"] / float(bank["scale"])
        x = normalize(bank["bridge_validation"], previous)
        clock = bank["clock_validation"] if key == "mining" else None
    settings = bh.validate(hidden, base, error, x, task.delays, clock, previous["validation_prefix"])
    prefix = settings["validation_prefix"]
    y = base + error
    grids = {m: [] for m in ("SOLID_Tuned", "ADAPT_Z_Online")}
    for tau in task.delays:
        _, before, _ = bh.due_limits(len(y), tau, clock)
        solid = v2.solid_predictions(hidden, base, y, before, head, bias, v2.SOLID_LRS, device)
        _, adapt = v2.adapt_replay(adapter, lambda t: (hidden[t], base[t]), y, tau, clock, head, v2.ADAPT_LRS)
        for method, estimates in (("SOLID_Tuned", solid), ("ADAPT_Z_Online", adapt)):
            grids[method].append(np.mean((estimates[prefix:] - y[prefix:, None]) ** 2, axis=0))
        print(f"{key} baseline validation delay={tau} complete", flush=True)
    for method, lrs in (("SOLID_Tuned", v2.SOLID_LRS), ("ADAPT_Z_Online", v2.ADAPT_LRS)):
        mse = np.asarray(grids[method])
        settings[method] = {"lr": lrs[int(mse.mean(0).argmin())],
                            "grid": [{"lr": lr, "mse_by_delay": row.tolist()} for lr, row in zip(lrs, mse.T)]}
    save_json(RESULTS / f"calibrated_{key}.json", settings)
    print(f"{key} parameters={settings['parameters']}, "
          f"SOLID lr={settings['SOLID_Tuned']['lr']}, ADAPT-Z lr={settings['ADAPT_Z_Online']['lr']}", flush=True)


def lock_method():
    settings = {k: get(RESULTS / f"calibrated_{k}.json") for k in TASKS}
    methods = ("DCRA", "DCRA-SG")
    ratios = {key: {m: float(np.mean(np.array(s["validation_scaled_mse"][m]) /
                                   s["validation_scaled_mse"]["Frozen_GRU"])) for m in methods}
              for key, s in settings.items()}
    pooled = {m: float(np.mean([r[m] for r in ratios.values()])) for m in methods}
    chosen = min(methods, key=pooled.__getitem__)
    save_json(RESULTS / "locked_method.json", {"method": chosen, "normalized_validation_mse": pooled,
              "by_task": ratios, "rule": "Minimum equally weighted validation MSE/Frozen, with an exact tie resolved to plain DCRA."})
    print(f"Locked {chosen} from validation only: {pooled}", flush=True)
    return chosen


def rows_for(predictions, test, scaler, switch, fields, timings=None):
    from dcra.data.stream import summarize

    scale, mean = float(scaler.scale_[0]), float(scaler.mean_[0])
    post = None
    if switch is not None:
        post = np.zeros(len(test.y_raw), dtype=bool)
        for event in np.flatnonzero(switch):
            post[event:event + fields["tau"]] = True
    rows, frozen_windows = [], None
    for method, standardized in predictions.items():
        estimates = standardized * scale + mean
        sse = np.square(estimates - test.y_raw)
        latency = None if timings is None else timings.get(method)
        metrics, windows = summarize(test.y_raw, estimates, sse, latency, frozen_windows)
        if frozen_windows is None:
            if not method.startswith("Frozen_"):
                raise ValueError("First prediction must be the matched frozen reference")
            frozen_windows = windows
        rows.append({**fields, "method": method, **metrics,
                     "post_switch_rmse": float(np.sqrt(sse[post].mean())) if post is not None else None,
                     "post_switch_rows": int(post.sum()) if post is not None else None,
                     "latency_sample_steps": min(len(test.y_raw), 1536) if latency is not None else None})
    return rows


def bh_predictions(hidden, base, error, x, tau, clock, params, seeds):
    predictions = {}
    for sg in (False, True):
        chosen = {key: p for key, p in params.items() if (key == "DCRA-SG") == sg}
        if chosen:
            issued, risk, z, _ = bh.traces(hidden, base, error, x, tau, clock=clock, sg=sg,
                                           seed=seeds["sg" if sg else "normal"])
            predictions.update({key: base + bh.mix(issued, risk, z, tau, p)[0] for key, p in chosen.items()})
    return predictions


def timed_hedge(graph, x, y, tau, clock, method, p, seed, width):
    predicted = np.empty(len(y))

    def score(t, base, issued, risk, raw, z):
        predicted[t] = base + bh.mix(issued, risk, z, tau, p)[0]
        _ = (predicted[t] - y[t]) ** 2

    start = perf_counter_ns()
    bh.replay(graph, x, lambda t, b: y[t] - b, tau, width, consume=score, clock=clock,
              use_lev=bool(p.kappa_lev), use_traj=bool(p.kappa_traj), sg=method == "DCRA-SG", seed=seed)
    return (perf_counter_ns() - start) / (1e6 * len(y)), predicted


def evaluate_gru(key, tau, device):
    from dcra.data.preprocess import test_data
    from dcra.methods._trajectory_gate import GraphBackbone

    task, model, head, bias, adapter = load_gru(key, device)
    settings = get(RESULTS / f"calibrated_{key}.json")
    previous = old_setup(key)
    test, scaler, bridge, clock, switch = test_data(task)
    x = normalize(bridge, previous)
    sequences = torch.from_numpy(test.sequences).to(device)
    hidden, base = embed(model, sequences)
    y = test.y_scaled.astype(np.float64)
    _, before, _ = bh.due_limits(len(y), tau, clock)
    params = bh.variants(bh.Parameters(**settings["parameters"]))
    seeds = settings["seed"][str(tau)]
    predictions = {"Frozen_GRU": base, **bh_predictions(hidden, base, y - base, x, tau, clock, params, seeds)}
    lr_solid, lr_adapt = (settings[key]["lr"] for key in ("SOLID_Tuned", "ADAPT_Z_Online"))
    predictions["SOLID_Tuned"] = v2.solid_predictions(hidden, base, y, before, head, bias, (lr_solid,), device)[:, 0]
    _, adapt = v2.adapt_replay(adapter, lambda t: (hidden[t], base[t]), y, tau, clock, head, (lr_adapt,))
    predictions["ADAPT_Z_Online"] = adapt[:, 0]
    graph = GraphBackbone(model, sequences)
    n = min(1536, len(y))
    short_clock = None if clock is None else clock[:n]
    timings, agreement = {}, {}
    for method, p in params.items():
        seed = seeds["sg" if method == "DCRA-SG" else "normal"]
        timings[method], timed = timed_hedge(graph, x[:n], y[:n], tau, short_clock, method, p, seed, hidden.shape[1])
        agreement[method] = float(np.sqrt(np.mean((timed - predictions[method][:n]) ** 2)))
    timings["SOLID_Tuned"], timed = v2.timed_solid(graph, y[:n], tau, short_clock, head, bias, lr_solid, device)
    agreement["SOLID_Tuned"] = float(np.sqrt(np.mean((timed - predictions["SOLID_Tuned"][:n]) ** 2)))
    timings["ADAPT_Z_Online"], timed = v2.adapt_replay(adapter, graph, y[:n], tau, short_clock, head, (lr_adapt,))
    agreement["ADAPT_Z_Online"] = float(np.sqrt(np.mean((timed[:, 0] - predictions["ADAPT_Z_Online"][:n]) ** 2)))
    from dcra.evaluation.latency import assert_agreement

    assert_agreement(agreement)
    rows = rows_for(predictions, test, scaler, switch, {"task": key, "target": task.target, "tau": tau,
                    "backbone": "GRU", "test_rows": len(y)}, timings)
    for r in rows:
        r["timing_parity_rms_scaled"] = agreement.get(r["method"])
    save_json(RESULTS / f"gru_{key}_{tau}.json", {"rows": rows})
    print(f"{key} tau={tau}: " + ", ".join(f"{r['method']}={r['rmse']:.7g}/{r['latency_ms_per_step']}"
                                           for r in rows), flush=True)


def jit_estimates(hidden, base, errors, before, candidates, device):
    """Causal neighbor retrieval with a joint solve for alternative observed responses."""
    errors = np.asarray(errors)
    if errors.ndim == 1:
        errors = errors[:, None]
    pred = {c: np.repeat(base[:, None], errors.shape[1], axis=1) for c in candidates}
    limit = max(c[0] for c in candidates)
    for t, indices, distances in sota.neighborhoods(hidden, before, limit, device):
        if not len(indices):
            continue
        values = errors[indices]
        for k, reg, mode in candidates:
            chosen = indices[:k]
            response = values[:k] if mode == "residual" else values[:k] + base[chosen, None]
            estimate = sota.jitl_fit(hidden[t], hidden[chosen], distances[:k], response, reg)
            pred[k, reg, mode][t] = estimate + base[t] if mode == "residual" else estimate
    return pred


def baseline_paths(hidden, error, beta, lr, rls):
    from dcra.reproduction.prepare_folds import adam_path

    vectors = ridge.augment(hidden)
    return {"EWMA_Bias": np.r_[0., lfilter([beta], [1., beta - 1.], error)],
            **({"Delayed_OFT": adam_path(vectors, error, lr)} if lr is not None else {}),
            "Delayed_RLS": ridge.ridge_weight_path(vectors, error, *rls)}


def predict_paths(hidden, base, before, paths):
    vectors = ridge.augment(hidden)
    return {m: base + (v[before] if v.ndim == 1 else np.einsum("ij,ij->i", vectors, v[before]))
            for m, v in paths.items()}


def tune_backbone(hidden, base, error, delays, tree, device):
    from dcra.reproduction.prepare_folds import adam_path
    from dcra.methods.baselines.classical import BETAS, LEARNING_RATES

    vectors = ridge.augment(hidden)
    before = {tau: bh.due_limits(len(hidden), tau)[1] for tau in delays}
    betas = {b: np.r_[0., lfilter([b], [1., b - 1.], error)] for b in BETAS}
    lrs = {} if tree else {lr: adam_path(vectors, error, lr) for lr in LEARNING_RATES}
    selected = ridge.tune_ridge(hidden, error, delays)[0]
    rows, jit_mse = {}, []
    for tau, index in before.items():
        best_beta = min(BETAS, key=lambda b: np.mean((error - betas[b][index]) ** 2))
        best_lr = None if tree else min(lrs, key=lambda lr: np.mean((error - np.einsum("ij,ij->i", vectors, lrs[lr][index])) ** 2))
        rows[str(tau)] = {"beta": best_beta, "lr": best_lr}
        if tree:
            options = tuple(c for c in sota.JIT_GRID if c[2] == "residual")
            p = jit_estimates(hidden, base, error, index, options, device)
            jit_mse.append({c: float(np.mean((v[:, 0] - base - error) ** 2)) for c, v in p.items()})
    return {"by_tau": rows, "rls": (selected["forgetting"], selected["ridge"]),
            "jit": min(jit_mse[0], key=lambda c: np.mean([m[c] for m in jit_mse])) if tree else None}


def evaluate_backbone(key, backbone, device):
    from dcra.reproduction.transfer import load_data, name

    task, data, x_val, x_test, switch = load_data(key)
    prefix = name(key, backbone)
    with np.load(RESULTS / f"{prefix}_features.npz") as bank:
        h_val, p_val, h_test, p_test = (bank[k] for k in ("h_validation", "base_validation", "h_test", "base_test"))
    e_val, e_test = data.validation.y_scaled - p_val, data.test.y_scaled - p_test
    previous = old_setup(key)
    x_val, x_test = normalize(x_val, previous), normalize(x_test, previous)
    selected = get(RESULTS / "locked_method.json")["method"]
    settings = get(RESULTS / f"calibrated_{key}.json")
    configs = bh.variants(bh.Parameters(**settings["parameters"]))
    cfg = {m: configs[m] for m in ("DCRA w/o Hazard", selected)}
    tune = tune_backbone(h_val, p_val, e_val, task.delays, backbone == "LightGBM", device)
    prefix_size = settings["validation_prefix"]
    rows, seeds_by_delay, paths_by_setting = [], {}, {}
    for tau in task.delays:
        is_sg = selected == "DCRA-SG"
        _, _, _, seed = bh.traces(h_val, p_val, e_val, x_val, tau, prefix=prefix_size, sg=is_sg)
        seeds_by_delay[str(tau)] = seed
        seeds = {"normal": seed, "sg": seed}
        _, before, _ = bh.due_limits(len(e_test), tau)
        t = tune["by_tau"][str(tau)]
        setting = t["beta"], t["lr"]
        if setting not in paths_by_setting:
            paths_by_setting[setting] = baseline_paths(h_test, e_test, *setting, tune["rls"])
        forecasts = {"Frozen_Backbone": p_test, **predict_paths(h_test, p_test, before, paths_by_setting[setting])}
        if backbone == "LightGBM":
            jit = tune["jit"]
            forecasts["Delayed_JITL"] = jit_estimates(h_test, p_test, e_test, before, (jit,), device)[jit][:, 0]
        forecasts.update(bh_predictions(h_test, p_test, e_test, x_test, tau, None, cfg, seeds))
        rows.extend(rows_for(forecasts, data.test, data.y_scaler, switch, {"task": key, "target": task.target,
                            "tau": tau, "backbone": backbone, "test_rows": len(e_test)}))
        print(f"{key} {backbone} tau={tau} evaluated", flush=True)
    save_json(RESULTS / f"transfer_{prefix}.json", {"rows": rows, "baselines": tune, "bh_seed": seeds_by_delay})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "evaluate", "lock"))
    parser.add_argument("key", nargs="?", choices=TASKS)
    parser.add_argument("tau", nargs="?", type=int)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.mode == "lock":
        lock_method()
        return
    device = gpu_worker(f"{args.mode} {args.key} {args.tau}")
    if args.mode == "calibrate":
        calibrate(args.key, device)
    else:
        evaluate_gru(args.key, args.tau, device)


if __name__ == "__main__":
    main()
