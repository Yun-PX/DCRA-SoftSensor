"""Calibrate one task or evaluate a single comparator fits task and delay."""

import argparse
from collections import deque
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import gpu_worker, save_json
from dcra.reproduction.hedge_worker import normalization
from dcra.methods import _six_experts as bh
from dcra.methods.baselines import otsf_tta as sota

import numpy as np
import torch


RESULTS = OUTPUT_ROOT / "comparator_fits"
RESIDUAL_FOLDS_DIR = OUTPUT_ROOT / "residual_folds"
TRAJECTORY_HEDGE_DIR = OUTPUT_ROOT / "trajectory_hedge"
REFERENCES = ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT", "Delayed_RLS")
LATENCY_STEPS = 1536
VERSION = 1


def setup_for(key):
    return json.loads((RESULTS / f"calibrated_{key}.json").read_text(encoding="utf-8"))


def head_arrays(model):
    return model.head.weight.detach().cpu().numpy()[0], float(model.head.bias.detach().cpu()[0])


def train_offset(method, key, data, taus, device):
    tensors = []
    for hidden, error, clock, head in data:
        features, targets = [], []
        for tau in taus:
            _, before, _ = bh.due_limits(len(error), tau, clock)
            seen, x = sota.feature_rows(method, hidden, error, tau, before, head)
            features.append(x)
            targets.append(error[seen])
        tensors.append((torch.as_tensor(np.concatenate(features), device=device),
                        torch.as_tensor(np.concatenate(targets), dtype=torch.float32, device=device),
                        torch.as_tensor(head, dtype=torch.float32, device=device)))
    train_x, train_y, train_head = tensors[0]
    val_x, val_y, val_head = tensors[1]
    # Every delay has the same validation denominator. Pre-arrival errors are
    # constant across epochs and candidates, so include them as a fixed term.
    _, val_error, val_clock, _ = data[1]
    pre_arrival_sse = sum(np.square(val_error[bh.due_limits(len(val_error), tau, val_clock)[1] == 0]).sum()
                          for tau in taus)
    denominator = len(val_error) * len(taus)
    best = None
    candidates = []
    init_mse = (val_y.square().sum().item() + pre_arrival_sse) / denominator
    for lr, decay in product((1e-4, 1e-3), (1e-4, 1e-3)):
        torch.manual_seed(42)
        net = sota.OffsetNetwork(method).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
        best_epoch, best_mse = 0, float("inf")
        for epoch in range(1, 61):
            for idx in torch.randperm(len(train_x), device=device).split(512):
                optimizer.zero_grad(set_to_none=True)
                loss = (net(train_x[idx], train_head) - train_y[idx]).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                optimizer.step()
            with torch.no_grad():
                mse = ((net(val_x, val_head) - val_y).square().sum().item() + pre_arrival_sse) / denominator
            if mse < best_mse - 1e-7:
                best_mse, best_epoch = mse, epoch
                selected = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if epoch - best_epoch >= 8:
                break
        if best_epoch == 0:
            raise FloatingPointError(f"{method} fit did not yield a finite validation loss")
        settings = {"weight_decay": decay, "lr": lr, "epoch": best_epoch, "validation_mse_scaled": best_mse}
        candidates.append(settings)
        if best is None or best_mse < best[0]["validation_mse_scaled"]:
            best = settings, selected
    path = (CHECKPOINTS / "comparator_fits") / f"{method}_{key}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(best[1], temporary)
    temporary.replace(path)
    return {"selected": best[0], "grid": candidates, "initial_frozen_mse_scaled": init_mse}


def calibrate(key, device, *, offsets_only=False):
    from dcra.data.preprocess import task_for
    from dcra.backbones.gru import load_base

    task = task_for(key)
    backbone, _ = load_base(task.checkpoint, task.target, device)
    head, bias = head_arrays(backbone)
    fold_path = (CHECKPOINTS / f"initial_fits/fold1_base_gru_{task.target.lower()}.pt"
                 if task.dataset == "gas" else (CHECKPOINTS / "residual_folds") / f"residual_folds_fold1_{key}.pt")
    fold, _ = load_base(fold_path, task.target, device)
    fold_head, _ = head_arrays(fold)
    source = json.loads((RESIDUAL_FOLDS_DIR / f"setup_{key}.json").read_text(encoding="utf-8"))
    mean, std = normalization(key)
    with np.load(RESIDUAL_FOLDS_DIR / f"residual_banks_{key}.npz") as bank:
        hidden = bank["h_validation"]
        scale = float(bank["scale"])
        error = bank["error_validation"] / scale
        clock = bank["clock_validation"] if key == "mining" else None
        x = (bank["bridge_validation"] - mean) / std
        train = (bank["h_train"], bank["error_train"] / float(bank["train_fold_scale"]),
                 bank["clock_train"] if key == "mining" else None, fold_head)
    base = (hidden @ head + bias).astype(np.float64)
    if offsets_only:
        settings = setup_for(key)
        for name in ("Proceed", "ADAPT_Z"):
            settings["sota"][name] = train_offset(name, key, (train, (hidden, error, clock, head)), task.delays, device)
            print(f"{key} {name}: {settings['sota'][name]['selected']}", flush=True)
        save_json(RESULTS / f"calibrated_{key}.json", settings)
        return
    prefix = min(512, max(64, len(error) // 5))
    grids = {k: [] for k in ("bh", "Delayed_JITL", "SOLID", "TAFAS")}
    seeds = {}
    for tau in task.delays:
        experts, risks = np.empty((len(error), 6)), np.empty((len(error), 6))
        raw, z = np.empty((len(error), 4)), np.empty((len(error), 4))
        _, before, after = bh.due_limits(len(error), tau, clock)

        def record(t, baseline, issued, risk, shift, standardized, ref):
            experts[t], risks[t], raw[t], z[t] = issued, risk, shift, standardized

        def seed():
            result = bh.steady_seed(raw[:prefix])
            seeds[str(tau)] = result
            return result

        bh.replay(lambda t: (hidden[t], base[t]), x, lambda t, b: error[t], tau,
                  consume=record, clock=clock, seed=seed, seed_at=prefix)
        sl = slice(prefix, None)
        grids["bh"].append([float(np.mean((bh.mix(experts[sl], risks[sl], raw[sl], z[sl], tau, p)[0]
                                           - error[sl]) ** 2)) for p in bh.GRID])
        predictions = sota.local_predictions(hidden, base, error, before, sota.JIT_GRID, sota.SOLID_LR,
                                             head, bias, device)
        predictions["TAFAS"] = sota.tafas_predictions(hidden, base, error, before, after, sota.TAFAS_LR, head)
        for method, values in predictions.items():
            grids[method].append(np.mean((values[sl] - (base[sl] + error[sl])[:, None]) ** 2, axis=0))
        print(f"{key} validation delay {tau} complete", flush=True)

    def select(name, candidates):
        mse = np.asarray(grids[name]) * scale ** 2
        average = mse.mean(0)
        best = int(average.argmin())
        return {"selected": candidates[best], "grid": [{"parameters": p, "mse": float(value),
                 "mse_by_delay": row.tolist()} for p, value, row in zip(candidates, average, mse.T)]}

    learned = {name: train_offset(name, key, (train, (hidden, error, clock, head)), task.delays, device)
               for name in ("Proceed", "ADAPT_Z")}
    calibrations = {"Delayed_JITL": select("Delayed_JITL", [{"k": k, "ridge": r, "mode": m} for k, r, m in sota.JIT_GRID]),
                    "SOLID": select("SOLID", [{"lr": lr} for lr in sota.SOLID_LR]),
                    "TAFAS": select("TAFAS", [{"lr": lr} for lr in sota.TAFAS_LR]), **learned}
    settings = {"version": VERSION, "task": key, "target": task.target, "delays": task.delays, "data": source["data"],
                "bridge_train_mean": mean.tolist(), "bridge_train_std": std.tolist(), "validation_prefix": prefix,
                "validation_rows": len(error), "seeds_by_delay": seeds, "bh": select("bh", [asdict(p) for p in bh.GRID]),
                "sota": calibrations, "backbone": task.checkpoint.name}
    save_json(RESULTS / f"calibrated_{key}.json", settings)
    print(f"{key} BH {settings['bh']['selected']}; external {[(m, r['selected']) for m, r in calibrations.items()]}", flush=True)


@torch.no_grad()
def embed(model, sequences):
    hidden = torch.cat([model.encode(part) for part in sequences.split(512)])
    return hidden.cpu().numpy(), model.head(hidden).reshape(-1).cpu().numpy().astype(np.float64)


def timed_external(method, read_backbone, y, tau, clock, head, bias, settings, model, device):
    now, before, after = bh.due_limits(len(y), tau, clock)
    predict, update = None, None
    if method in ("Delayed_JITL", "SOLID"):
        memory = sota.ReleasedMemory(device, settings.get("k", sota.CONTEXT))

        def update(h, b, target):
            memory.add(h, b, target)

        def predict(h, b):
            if memory.count == 0:
                return b
            x, error, target, distance = memory.neighbors(h)
            if method == "SOLID":
                return sota.solid(h, x, target, head, bias, (settings["lr"],))[0]
            residual = settings["mode"] == "residual"
            return sota.jitl_fit(h, x, distance, error if residual else target, settings["ridge"]) + (b if residual else 0.)
    else:
        adapter = sota.TAFAS(head, (settings["lr"],)) if method == "TAFAS" else sota.OffsetStream(model, head, tau)

        def update(h, b, target):
            adapter.update(h, target - b)

        def predict(h, b):
            value = adapter.predict(h, b)
            return value[0] if method == "TAFAS" else value

    pending, prediction = deque(), np.empty(len(now))
    arrived = 0

    def release(limit):
        nonlocal arrived
        while arrived < limit:
            h, base = pending.popleft()
            update(h, base, y[arrived])
            arrived += 1

    start = perf_counter_ns()
    for t in range(len(now)):
        release(before[t])
        hidden, base = read_backbone(t)
        pending.append((hidden, base))
        prediction[t] = predict(hidden, base)
        _ = (prediction[t] - y[t]) ** 2
        release(after[t])
    return (perf_counter_ns() - start) / (1e6 * len(now)), prediction


def trace_switches(key, tau, switch, weights, hazard):
    events = np.flatnonzero(switch)
    if len(events) != 131 or events[0] < tau or events[-1] + tau > len(weights):
        raise ValueError("Expected 131 TEP-34 transitions with complete event windows")
    values = np.column_stack((weights, hazard, hazard > 0.))
    pre = np.stack([values[t - tau:t].mean(0) for t in events])
    post = np.stack([values[t:t + tau].mean(0) for t in events])
    cols = [*bh.EXPERTS, "h_traj", "h_lev_fast", "h_lev_med", "h_lev_slow",
            "trigger_traj", "trigger_lev_fast", "trigger_lev_med", "trigger_lev_slow"]
    return {"task": key, "tau": tau, "events": len(events), "columns": cols,
            "pre": pre.mean(0).tolist(), "post": post.mean(0).tolist(), "change": (post - pre).mean(0).tolist(),
            "per_event": [{"step": int(t), "pre": p.tolist(), "post": q.tolist()} for t, p, q in zip(events, pre, post)]}


def evaluate(key, tau, device):
    from dcra.data.preprocess import task_for, test_data
    from dcra.backbones.gru import load_base
    from dcra.methods.baselines.ridge import DelayedRidge
    from dcra.methods._trajectory_gate import GraphBackbone
    from dcra.data.stream import summarize

    task, settings = task_for(key), setup_for(key)
    test, scaler, x, clock, switch = test_data(task)
    x = (x - settings["bridge_train_mean"]) / settings["bridge_train_std"]
    model, _ = load_base(task.checkpoint, task.target, device)
    head, bias = head_arrays(model)
    sequences = torch.from_numpy(test.sequences).to(device)
    hidden, base = embed(model, sequences)
    y = test.y_scaled.astype(np.float64)
    error = y - base
    n = len(y)
    _, before, after = bh.due_limits(n, tau, clock)
    scale, mean = float(scaler.scale_[0]), float(scaler.mean_[0])
    params = bh.variants(bh.Parameters(**settings["bh"]["selected"]))
    ordered = tuple(params)
    seed = settings["seeds_by_delay"][str(tau)]
    experts, risks, raw, z = np.empty((n, 6)), np.empty((n, 6)), np.empty((n, 4)), np.empty((n, 4))
    historical = json.loads((TRAJECTORY_HEDGE_DIR / "trajectory_hedge_summary.json").read_text(encoding="utf-8"))["metrics"]
    old = {r["method"]: r for r in historical if r["task"] == key and r["tau"] == tau and r["method"] in REFERENCES}
    reference = None

    def record(t, baseline, issued, risk, shift, standardized, ref):
        experts[t], risks[t], raw[t], z[t] = issued, risk, shift, standardized

    bh.replay(lambda t: (hidden[t], base[t]), x, lambda t, b: y[t] - b, tau, consume=record,
              clock=clock, configs=tuple(params.values()), seed=seed, reference=reference)
    predictions, weights = {}, {}
    for method, config in params.items():
        correction, weights[method] = bh.mix(experts, risks, raw, z, tau, config)
        predictions[method] = base + correction
        if not np.allclose(weights[method].sum(1), 1.) or not np.isfinite(correction).all():
            raise FloatingPointError(f"Invalid expert mixture for {method}")

    selected = {key: value["selected"] for key, value in settings["sota"].items()}
    jit = selected["Delayed_JITL"]
    predictions.update({name: a[:, 0] for name, a in sota.local_predictions(
        hidden, base, error, before, ((jit["k"], jit["ridge"], jit["mode"]),), (selected["SOLID"]["lr"],),
        head, bias, device).items()})
    del predictions["SOLID"]
    predictions["TAFAS"] = sota.tafas_predictions(hidden, base, error, before, after, (selected["TAFAS"]["lr"],), head)[:, 0]
    networks = {}
    for method in ("Proceed",):
        net = sota.OffsetNetwork(method).to(device).eval()
        net.load_state_dict(torch.load((CHECKPOINTS / "comparator_fits") / f"{method}_{key}.pt", map_location=device, weights_only=True))
        predictions[method] = base + sota.offsets(net, hidden, error, (tau,), clock, head, device)[0]
        networks[method] = net

    graph = GraphBackbone(model, sequences)
    frozen = base * scale + mean
    frozen_metrics, frozen_windows = summarize(test.y_raw, frozen, (frozen - test.y_raw) ** 2, 0.)
    if not np.isclose(frozen_metrics["rmse"], old["Frozen_GRU"]["rmse"], rtol=1e-5):
        raise RuntimeError("trajectory hedge frozen RMSE reproduction failed")
    fields = {"task": key, "dataset": task.dataset, "target": task.target, "tau": tau, "test_rows": n,
              "delay_minutes": tau * settings["data"]["refresh_minutes"]}
    rows = [old[m] for m in REFERENCES]
    post = np.zeros(n, dtype=bool) if switch is not None else None
    if switch is not None:
        for t in np.flatnonzero(switch):
            post[t:t + tau] = True

    size = min(LATENCY_STEPS, n)
    timing_clock = None if clock is None else clock[:size]
    timing_prediction = np.empty(size)
    timing_audit = {}
    for method, standardized in predictions.items():
        if method in params:
            config = params[method]

            def timing_score(t, baseline, expert, risk, raw, z, ref):
                correction, _ = bh.mix(expert, risk, raw, z, tau, config)
                timing_prediction[t] = baseline + correction
                _ = (timing_prediction[t] - y[t]) ** 2

            start = perf_counter_ns()
            bh.replay(graph, x[:size], lambda t, b: y[t] - b, tau, consume=timing_score, clock=timing_clock,
                      configs=(config,), seed=seed)
            latency = (perf_counter_ns() - start) / (1e6 * size)
        else:
            latency, timing_prediction = timed_external(method, graph, y[:size], tau, timing_clock, head, bias,
                                                        selected[method], networks.get(method), device)
        diff = standardized[:size] - timing_prediction
        audit = float(np.sqrt(np.mean(diff ** 2)))
        if not np.isfinite(audit) or audit > .006:
            raise RuntimeError(f"{method} standalone replay mismatch (scaled RMS {audit:g})")
        timing_audit[method] = audit
        prediction = standardized * scale + mean
        sse = (prediction - test.y_raw) ** 2
        metrics, _ = summarize(test.y_raw, prediction, sse, latency, frozen_windows)
        if np.max(np.abs(standardized - base)) < 1e-12:
            metrics["ntr"] = 0.
        rows.append({**fields, "method": method, **metrics,
                     "post_switch_rmse": float(np.sqrt(sse[post].mean())) if post is not None else None,
                     "post_switch_rows": int(post.sum()) if post is not None else None,
                     "latency_sample_steps": size, "timing_protocol": "independent CUDA Graph backbone and predict-score-release"})
        print(f"{key} tau={tau} {method} RMSE={metrics['rmse']:.8f} ms={latency:.4f}", flush=True)

    stats = None
    if key == "tep_selected":
        hazard = bh.excess(z, params["DCRA-6B"].delta_0)
        stats = trace_switches(key, tau, switch, weights["DCRA-6B"], hazard)
    save_json(RESULTS / f"evaluated_{key}_{tau}.json", {"version": VERSION, "metrics": rows, "tep34_switches": stats,
              "standalone_prediction_rms_scaled": timing_audit})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("calibrate", "fit-offsets", "evaluate"))
    parser.add_argument("task")
    parser.add_argument("tau", nargs="?", type=int)
    args = parser.parse_args()
    device = gpu_worker(f"{args.job} {args.task} {args.tau}")
    if args.job in ("calibrate", "fit-offsets"):
        calibrate(args.task, device, offsets_only=args.job == "fit-offsets")
    else:
        evaluate(args.task, args.tau, device)


if __name__ == "__main__":
    main()
