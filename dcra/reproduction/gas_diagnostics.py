"""Evaluate the two Gas Turbine architecture controls in Appendix C.2."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import sys
import time


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import RESULTS, gpu_worker, launch, save_json, write_csv


TARGETS = ("NOX", "CO")
TAUS = (1, 6, 12, 24, 48)
OUT = "TrajProp_Out"
HYBRID = "TrajProp_Hybrid"
VARIANTS = {
    "blackbox": ("BlackBox_ResMLP", "B1", 24, False, "main"),
    "feat": ("TrajProp_Feat", "B3", 24, False, "main"),
}
GAS_BASELINES_DIR = OUTPUT_ROOT / "gas_baselines"


def checkpoint(target, variant):
    return (CHECKPOINTS / "initial_fits") / f"trajprop_{target.lower()}_{variant}.pt"


def fit(target, variant, device):
    import numpy as np
    import torch
    from torch.nn import functional as F

    from dcra.methods._trajectory_residual import OfflineFold, construct

    architecture, bridge, k, delta, _ = VARIANTS[variant]
    with np.load(RESULTS / f"oof_{target.lower()}.npz") as archive:
        train = OfflineFold(archive, "train", device)
        validation = OfflineFold(archive, "validation", device)
        scale = float(archive["y_scale"])
    torch.manual_seed(42)
    model = construct(architecture, bridge, delta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_points = torch.arange(len(train.h), device=device)
    val_points = torch.arange(len(validation.h), device=device)
    validation_batches = [(indices, validation.batch(indices, torch.full_like(indices, tau), k))
                          for tau in TAUS for indices in val_points.split(256)]
    best_error = float("inf")
    best_epoch = 0
    path = checkpoint(target, variant)
    for epoch in range(1, 41):
        model.train()
        # Independent OOF examples are sampled only from Fold 1. Their anchors are causal.
        order = torch.randperm(len(train_points), device=device)
        lags = torch.randint(1, 49, (len(order),), device=device)
        for indices, tau in zip(order.split(256), lags.split(256)):
            optimizer.zero_grad(set_to_none=True)
            predictions, _ = model(train.batch(indices, tau, k), train.head_effect)
            loss = F.mse_loss(predictions, train.residual[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            errors = [(model(inputs, validation.head_effect)[0] - validation.residual[indices]).square()
                      for indices, inputs in validation_batches]
            rmse = float(torch.cat(errors).mean().sqrt().item() * scale)
        if rmse < best_error:
            best_error, best_epoch = rmse, epoch
            temporary = path.with_suffix(".tmp")
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation_rmse": rmse}, temporary)
            temporary.replace(path)
        if epoch % 5 == 0:
            print(f"{target} {variant} epoch={epoch} validation RMSE={rmse:.6f}", flush=True)
        if epoch - best_epoch >= 8:
            break
    if not best_epoch:
        raise RuntimeError(f"No finite predictor checkpoint for {target} {variant}")
    print(f"{target} {variant}: best epoch={best_epoch}, validation RMSE={best_error:.6f}", flush=True)


def evaluate(target, tau, device):
    import numpy as np
    import torch

    from dcra.data.gas_turbine import load_gas_turbine
    from dcra.backbones.gru import load_base
    from dcra.methods._trajectory_residual import StreamingTrajProp, construct
    from dcra.methods.baselines.classical import FrozenGRU
    from dcra.data.stream import evaluate_stream, summarize

    data = load_gas_turbine(DATA / "raw/gas_turbine", target)
    base, _ = load_base((CHECKPOINTS / "gas_baselines") / f"base_gru_{target.lower()}.pt", target, device)
    test = data.test
    sequences = torch.from_numpy(test.sequences).to(device)
    with np.load(RESULTS / f"oof_{target.lower()}.npz") as oof:
        raw = torch.as_tensor(test.x_raw / oof["x_scale"], device=device, dtype=torch.float32)
        residual_to_base = float(oof["y_scale"] / data.y_scaler.scale_[0])
    inputs = list(zip(sequences, raw))

    def run_online(model, x, sync=None):
        return evaluate_stream(model, x, test.y_raw, test.y_scaled, tau=tau, y_scaler=data.y_scaler, synchronize=sync)

    frozen_predictions, frozen_error, frozen_time = run_online(FrozenGRU(base), sequences)
    frozen, frozen_windows = summarize(test.y_raw, frozen_predictions, frozen_error, frozen_time)
    gas_baselines_rows = json.loads((GAS_BASELINES_DIR / "gas_baselines_summary.json").read_text(encoding="utf-8"))["metrics"]
    selected_gas_baselines = {item["method"]: item for item in gas_baselines_rows if item["target"] == target and item["tau"] == tau}
    if not np.isclose(frozen["rmse"], selected_gas_baselines["Frozen_GRU"]["rmse"], rtol=1e-5):
        raise RuntimeError("initial fits Frozen_GRU did not reproduce gas baselines")
    rows = []
    diagnostics = None
    for variant, (method, bridge, k, delta, group) in VARIANTS.items():
        model = construct(method, bridge, delta).to(device)
        saved = torch.load(checkpoint(target, variant), map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"])
        model.eval().requires_grad_(False)
        trace = variant == "out" and target == "NOX" and tau in (12, 24)
        stream = StreamingTrajProp(base, model, k, tau, residual_to_base, 
                                   trace_length=len(inputs) if trace else 0)
        stream.prepare_gpu_replay(sequences[0])
        predictions, errors, latency = run_online(stream, inputs, None)
        metrics, windows = summarize(test.y_raw, predictions, errors, latency, frozen_windows)
        rows.append({"target": target, "tau": tau, "method": method, "variant": variant, "group": group,
                     "bridge": None if method == "BlackBox_ResMLP" else bridge, "k": k, "delta": delta,
                     "validation_epoch": saved["epoch"],
                     "validation_rmse": saved["validation_rmse"], "steady_state_execution": "cuda_graph", **metrics})
        if trace:
            null = np.asarray(stream.null_trace)
            mean_null = [float(null[t:t + 200].mean()) for t in range(0, len(null), 200)]
            diagnostics = {"rmse": windows.tolist(), "frozen_rmse": frozen_windows.tolist(), "alpha_0": mean_null,
                           "retention": [1.0 - value for value in mean_null]}
        print(f"{target} tau={tau} {variant} RMSE={metrics['rmse']:.6f} ms={latency:.4f}", flush=True)
    save_json(RESULTS / f"gas_eval_{target.lower()}_{tau}.json", {"metrics": rows, "diagnostics": diagnostics})




def aggregate():
    gas_baselines = json.loads((GAS_BASELINES_DIR / "gas_baselines_summary.json").read_text(encoding="utf-8"))["metrics"]
    baseline = {(row["target"], row["tau"], row["method"]): row for row in gas_baselines}
    rows = []
    diagnostics = {}
    for target in TARGETS:
        for tau in TAUS:
            for method in ("Frozen_GRU", "EWMA_Bias", "Delayed_OFT"):
                rows.append({**baseline[(target, tau, method)], "group": "gas_baselines", "variant": method})
            result = json.loads((RESULTS / f"gas_eval_{target.lower()}_{tau}.json").read_text(encoding="utf-8"))
            rows.extend(result["metrics"])
            if result["diagnostics"] is not None:
                diagnostics[str(tau)] = result["diagnostics"]
    write_csv(RESULTS / "gas_turbine_initial_fits.csv", rows)
    save_json(RESULTS / "gas_turbine_initial_fits.json", {"metrics": rows, "gates": diagnostics})
    print(f"Gas initial fits complete: {len(rows)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--additional-gpu-ids", type=int, nargs="+", default=[])
    parser.add_argument("--additional-ready-file", type=Path)
    parser.add_argument("--worker", choices=("oof", "fit", "eval"), help=argparse.SUPPRESS)
    parser.add_argument("--target", choices=TARGETS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--tau", type=int, choices=TAUS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        device = gpu_worker(f"{args.worker} {args.target} {args.variant or args.tau or ''}")
        if args.worker == "oof":
            from dcra.data.oof_residuals import build_oof

            build_oof(ROOT, RESULTS, args.target, device)
        elif args.worker == "fit":
            fit(args.target, args.variant, device)
        else:
            evaluate(args.target, args.tau, device)
        return

    def execute(tasks):
        pending = Queue()
        for task in tasks:
            pending.put(task)

        def run_queue(gpu, wait_for_ready):
            if wait_for_ready:
                while args.additional_ready_file and not args.additional_ready_file.exists():
                    if pending.empty():
                        return
                    time.sleep(3)
            while True:
                try:
                    options, name = pending.get_nowait()
                except Empty:
                    return
                launch(Path(__file__), options, name, gpu)

        with ThreadPoolExecutor(max_workers=len(args.gpu_ids) + len(args.additional_gpu_ids)) as pool:
            futures = [pool.submit(run_queue, gpu, False) for gpu in args.gpu_ids]
            futures += [pool.submit(run_queue, gpu, True) for gpu in args.additional_gpu_ids]
            for future in futures:
                future.result()

    execute([(["--worker", "oof", "--target", target], f"build_oof_{target.lower()}") for target in TARGETS
             if not (RESULTS / f"oof_{target.lower()}.npz").exists()])
    execute([(["--worker", "fit", "--target", target, "--variant", variant], f"fit_{target.lower()}_{variant}")
             for variant in VARIANTS for target in TARGETS if not checkpoint(target, variant).exists()])
    execute([(["--worker", "eval", "--target", target, "--tau", str(tau)], f"gas_eval_{target.lower()}_{tau}")
             for tau in TAUS for target in TARGETS if not (RESULTS / f"gas_eval_{target.lower()}_{tau}.json").exists()])
    aggregate()


if __name__ == "__main__":
    main()
