"""Train residual folds gates and evaluate independent delayed streams across four GPUs."""

import argparse
import json
from pathlib import Path
import sys


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import gpu_worker, save_json, write_csv
from dcra.reproduction.prepare_folds import RESULTS, TASKS, gpu_queue


GROUPS = {"gas": ("gas_nox", "gas_co"), "mining": ("mining",), "tep": ("tep_e", "tep_selected")}
GROUP_FILES = {"gas": "gas_turbine_residual_folds", "mining": "mining_residual_folds", "tep": "tep_residual_folds"}
DELAYS = {"gas": (1, 6, 12, 24, 48), "mining": (1, 3, 6, 12), "tep": (1, 4, 8, 16, 32)}


def variants(key):
    if key.startswith("gas_"):
        return {"hybrid_matched": ("TrajProp_Hybrid_Matched", 24, "oft")}
    return {}


def checkpoint(key, variant):
    return (CHECKPOINTS / "residual_folds") / f"gate_{key}_{variant}.pt"


def read_setup(key):
    return json.loads((RESULTS / f"setup_{key}.json").read_text(encoding="utf-8"))


def fit(key, variant, device):
    from copy import deepcopy

    import numpy as np
    import torch
    from torch.nn import functional as F
    from dcra.methods._trajectory_residual import TrajProp
    from dcra.methods._matched_residual import MatchedFold

    method, k, residual_kind = variants(key)[variant]
    metadata = read_setup(key)
    delays = metadata["delays"]
    width = metadata["data"]["bridge_width"]
    with np.load(RESULTS / f"residual_banks_{key}.npz") as arrays:
        scale = float(arrays["scale"])
        train = MatchedFold(arrays, "train", residual_kind, delays, k, device)
        validation = MatchedFold(arrays, "validation", residual_kind, delays, k, device)

    torch.manual_seed(42)
    gate = TrajProp("B3", input_dim=width).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-3)
    validation_groups = torch.arange(len(validation.h), device=device).split(256)
    best_rmse = float("inf")
    best_epoch = 0
    min_epochs = len(delays)
    initial_horizons = torch.randperm(len(train.h), device=device) % len(delays)
    for epoch in range(1, 33):
        gate.train()
        points = torch.randperm(len(train.h), device=device)
        # Across each cycle every OOF row is seen at every requested delay.
        horizon = (initial_horizons + epoch - 1) % len(delays)
        for group in points.split(256):
            inputs, truth = train.batch(group, horizon[group])
            optimizer.zero_grad(set_to_none=True)
            F.mse_loss(gate(inputs, None)[0], truth).backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.)
            optimizer.step()
        gate.eval()
        with torch.no_grad():
            total = torch.zeros((), device=device)
            for delay_index in range(len(delays)):
                for group in validation_groups:
                    inputs, truth = validation.batch(group, torch.full_like(group, delay_index))
                    total += (gate(inputs, None)[0] - truth).square().sum()
            rmse = float((total / (len(delays) * len(validation.h))).sqrt() * scale)
        if epoch >= min_epochs and rmse < best_rmse:
            best_rmse, best_epoch = rmse, epoch
            best_weights = deepcopy(gate.state_dict())
        if epoch == 1 or epoch % 5 == 0:
            print(f"{key} {method} K={k} epoch={epoch} val RMSE={rmse:.7f}", flush=True)
        if best_epoch and epoch - best_epoch >= 6:
            break
    if not best_epoch:
        raise RuntimeError(f"Nonfinite validation for {key} {variant}")
    path = checkpoint(key, variant)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": best_weights, "epoch": best_epoch, "validation_rmse": best_rmse,
                "residual_kind": residual_kind, "k": k, "input_dim": width}, temporary)
    temporary.replace(path)
    print(f"Best {key} {variant}: epoch={best_epoch} val RMSE={best_rmse:.7f}", flush=True)


def evaluate(key, tau, device):
    import numpy as np
    import torch
    from dcra.data.preprocess import reference_rows, task_for, test_data
    from dcra.backbones.gru import load_base
    from dcra.methods._trajectory_residual import TrajProp
    from dcra.methods._matched_residual import Stage2Stream
    from dcra.methods.baselines.classical import BiasCorrection, DelayedOFT, FrozenGRU
    from dcra.data.stream import evaluate_stream, summarize

    task = task_for(key)
    meta = read_setup(key)
    test, scaler, raw_bridge, clock, switch = test_data(task)
    base, _ = load_base(task.checkpoint, task.target, device)
    seq = torch.from_numpy(test.sequences).to(device)
    with np.load(RESULTS / f"residual_banks_{key}.npz") as archive:
        bridge = torch.as_tensor(raw_bridge / archive["bridge_scale"], dtype=torch.float32, device=device)
        if not np.isclose(scaler.scale_[0], float(archive["scale"])):
            raise RuntimeError("Test residual scale differs from OOF residual scale")
    paired = list(zip(seq, bridge))
    post_mask = None
    if switch is not None:
        post_mask = np.zeros(len(switch), dtype=bool)
        for t in np.flatnonzero(switch):
            post_mask[t:t + tau] = True
    base_fields = {"task": key, "dataset": task.dataset, "target": task.target, "tau": tau,
                   "delay_minutes": tau * meta["data"]["refresh_minutes"], "test_rows": len(test.y_raw)}

    def execute(model, features, warmup_sync=False):
        return evaluate_stream(model, features, test.y_raw, test.y_scaled, tau=tau, y_scaler=scaler, clock=clock,
                               synchronize=torch.cuda.synchronize if warmup_sync else None)

    def format_row(method, variant, value, reference, **extra):
        prediction, errors, latency = value
        metrics, windows = summarize(test.y_raw, prediction, errors, latency, reference)
        result = {**base_fields, "method": method, "variant": variant, **extra, **metrics,
                  "post_switch_rmse": float(np.sqrt(errors[post_mask].mean())) if post_mask is not None else None,
                  "post_switch_rows": int(post_mask.sum()) if post_mask is not None else None}
        return result, windows

    with torch.no_grad():
        for x in seq[:8]:
            base(x.unsqueeze(0)).item()
    frozen, frozen_windows = format_row("Frozen_GRU", "frozen", execute(FrozenGRU(base), seq), None, execution="eager")
    existing = {row["method"]: row for row in reference_rows(task) if row["tau"] == tau}
    beta, lr = meta["ewma_beta"][str(tau)], meta["oft_lr"][str(tau)]
    rows = []
    if existing:
        if not np.isclose(existing["Frozen_GRU"]["rmse"], frozen["rmse"], rtol=1e-5):
            raise RuntimeError("residual folds frozen results differ from the historical baseline")
        methods = ("Delayed_OFT",) if task.dataset == "gas" else ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT")
        for method in methods:
            rows.append({**existing[method], **base_fields, "variant": method, "execution": "historical_eager"})
    else:
        rows.append(frozen)
        rows.append(format_row("EWMA_Bias", "ewma", execute(BiasCorrection(base, beta), seq), frozen_windows,
                               selected_beta=beta, execution="eager")[0])
        rows.append(format_row("Delayed_OFT", "oft", execute(DelayedOFT(base, lr), seq, True), frozen_windows,
                               selected_lr=lr, execution="eager")[0])

    config = meta["rls_selected"]
    settings = (config["forgetting"], config["ridge"])
    experiments = {"rls": ("Delayed_RLS", 0, "rls"), **variants(key)}
    for variant, (method, k, residual_kind) in experiments.items():
        gate, saved = None, {}
        if k:
            saved = torch.load(checkpoint(key, variant), map_location=device, weights_only=True)
            gate = TrajProp("B3", input_dim=bridge.shape[1]).to(device)
            gate.load_state_dict(saved["state_dict"])
            gate.eval().requires_grad_(False)
        stream = Stage2Stream(base, gate, k=k, tau=tau, device=device, bridge_width=bridge.shape[1], clock=clock,
                              solver=settings if residual_kind == "rls" else None, lr=lr if residual_kind == "oft" else None)
        stream.prepare(seq[0])
        result = execute(stream, paired, bool(k))
        update_time = stream.rls_time_ns / stream.rls_updates / 1e6 if stream.rls_updates else None
        row, _ = format_row(method, variant, result, frozen_windows, execution="cuda_graph", k=k or None,
                            residual_training=residual_kind if k else None, validation_epoch=saved.get("epoch"),
                            validation_rmse=saved.get("validation_rmse"), rls_forgetting=settings[0] if stream.rls else None,
                            rls_ridge=settings[1] if stream.rls else None, rls_update_ms=update_time,
                            selected_lr=lr if residual_kind == "oft" else None)
        rows.append(row)
        print(f"{key} tau={tau} {variant} RMSE={row['rmse']:.8f} ms={row['latency_ms_per_step']:.4f} "
              f"RLS update ms={update_time}", flush=True)
    save_json(RESULTS / f"evaluation_{key}_{tau}.json", {"metrics": rows})


def aggregate(groups):
    data = {}
    for group in groups:
        rows = [row for key in GROUPS[group] for tau in DELAYS[group]
                for row in json.loads((RESULTS / f"evaluation_{key}_{tau}.json").read_text(encoding="utf-8"))["metrics"]]
        metadata = {key: read_setup(key) for key in GROUPS[group]}
        file = GROUP_FILES[group]
        data[group] = {"metrics": rows, "setup": metadata}
        write_csv(RESULTS / f"{file}.csv", rows)
        save_json(RESULTS / f"{file}.json", data[group])
        print(f"{group}: {len(rows)} result rows", flush=True)
    if len(data) == len(GROUPS):
        write_csv(RESULTS / "residual_folds_summary.csv", [row for group in data.values() for row in group["metrics"]])
        save_json(RESULTS / "residual_folds_summary.json", data)


def main(default_group="all"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=(*GROUPS, "all"), default=default_group)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--worker", choices=("fit", "eval"), help=argparse.SUPPRESS)
    parser.add_argument("--key", choices=TASKS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    parser.add_argument("--tau", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        device = gpu_worker(f"{args.worker} {args.key} {args.variant or args.tau}")
        if args.worker == "fit":
            fit(args.key, args.variant, device)
        else:
            evaluate(args.key, args.tau, device)
        return
    groups = tuple(GROUPS) if args.group == "all" else (args.group,)
    keys = [key for group in groups for key in GROUPS[group]]
    gpu_queue([(["--worker", key], f"prepare_{key}") for key in keys if not (RESULTS / f"setup_{key}.json").exists()],
              args.gpu_ids, ROOT / "dcra/reproduction/prepare_folds.py")
    gpu_queue([(["--worker", "fit", "--key", key, "--variant", variant], f"fit_{key}_{variant}")
               for key in keys for variant in variants(key) if not checkpoint(key, variant).exists()],
              args.gpu_ids, Path(__file__).resolve())
    evaluations = [(key, tau) for group in groups for tau in reversed(DELAYS[group]) for key in GROUPS[group]]
    # Longer, high-frequency TEP streams enter the queue first to reduce the idle tail.
    evaluations.sort(key=lambda item: item[0] != "tep_selected")
    gpu_queue([(["--worker", "eval", "--key", key, "--tau", str(tau)], f"evaluation_{key}_{tau}")
               for key, tau in evaluations if not (RESULTS / f"evaluation_{key}_{tau}.json").exists()],
              args.gpu_ids, Path(__file__).resolve())
    aggregate(groups)


if __name__ == "__main__":
    main()
