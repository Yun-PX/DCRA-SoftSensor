"""Train two frozen GRUs and run gas baselines delayed-feedback experiments on four GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
RESULTS = OUTPUT_ROOT / "gas_baselines"
TARGETS = ("NOX", "CO")
TAUS = (1, 6, 12, 24, 48)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def worker(kind, target, tau):
    import numpy as np
    import torch

    from dcra.data.gas_turbine import load_gas_turbine
    from dcra.backbones.gru import load_base, train_base
    from dcra.methods.baselines.classical import BETAS, LEARNING_RATES, BiasCorrection, DelayedOFT, FrozenGRU
    from dcra.data.stream import evaluate_stream, summarize

    torch.set_num_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("A worker must see exactly one CUDA device")
    device = torch.device("cuda:0")
    print(f"{kind} {target} tau={tau} GPU={os.environ['CUDA_VISIBLE_DEVICES']} "
          f"{torch.cuda.get_device_name(device)}", flush=True)
    data = load_gas_turbine(DATA / "raw/gas_turbine", target)
    checkpoint = (CHECKPOINTS / "gas_baselines") / f"base_gru_{target.lower()}.pt"
    if kind == "train":
        train_base(data, target, checkpoint, device)
        return

    base, training = load_base(checkpoint, target, device)
    validation_x = torch.from_numpy(data.validation.sequences).to(device)
    test_x = torch.from_numpy(data.test.sequences).to(device)
    with torch.no_grad():
        embeddings = torch.cat([base.encode(batch) for batch in validation_x.split(256)])
        base_predictions = base.head(embeddings).squeeze(-1).cpu().numpy()
        for x in test_x[:8]:
            base(x.unsqueeze(0)).item()

    def execute(model, split, sequences, *, sync=False):
        predictions, errors, latency = evaluate_stream(
            model, sequences, split.y_raw, split.y_scaled, tau=tau, y_scaler=data.y_scaler,
            synchronize=torch.cuda.synchronize if sync else None,
        )
        return predictions, errors, latency

    def validation_rmse(model):
        _, errors, _ = execute(model, data.validation, validation_x)
        return float(np.sqrt(errors.mean()))

    naive_val_rmse = validation_rmse(BiasCorrection(base, 1.0, base_predictions))
    beta_scores = {beta: validation_rmse(BiasCorrection(base, beta, base_predictions)) for beta in BETAS}
    lr_scores = {lr: validation_rmse(DelayedOFT(base, lr, embeddings)) for lr in LEARNING_RATES}
    beta = min(beta_scores, key=beta_scores.get)
    lr = min(lr_scores, key=lr_scores.get)
    print(f"Selected from validation: beta={beta}, lr={lr}", flush=True)

    results = []
    frozen_windows = None
    timeline = {}
    models = (
        ("Frozen_GRU", FrozenGRU(base), None, None),
        ("Naive_Bias", BiasCorrection(base, 1.0), None, None),
        ("EWMA_Bias", BiasCorrection(base, beta), beta, None),
        ("Delayed_OFT", DelayedOFT(base, lr), None, lr),
    )
    for method, model, selected_beta, selected_lr in models:
        predictions, errors, latency = execute(model, data.test, test_x, sync=method == "Delayed_OFT")
        metrics, windows = summarize(data.test.y_raw, predictions, errors, latency, frozen_windows)
        if method == "Frozen_GRU":
            frozen_windows = windows
        if tau == 24:
            timeline[method] = windows.tolist()
        results.append({
            "target": target, "tau": tau, "effective_tau": tau, "method": method,
            "selected_beta": selected_beta, "selected_lr": selected_lr, **metrics,
        })
        print(f"{target} tau={tau} {method}: RMSE={metrics['rmse']:.6f}, "
              f"latency={latency:.4f} ms", flush=True)

    oracle = None
    if tau == 1:
        best_index = 1 if naive_val_rmse <= beta_scores[beta] else 2
        oracle = {**results[best_index], "method": "Oracle_Lag1_Bias",
                  "oracle_source": results[best_index]["method"]}
    save_json(RESULTS / f"job_{target.lower()}_{tau}.json", {
        "metrics": results, "oracle": oracle, "timeline": timeline, "training": training,
        "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"]), "test_rows": len(data.test.y_raw),
        "validation_rmse": {"naive": naive_val_rmse, "beta": beta_scores, "lr": lr_scores},
    })


def run_gpu(kind, target, gpu, tau=None):
    name = f"train_{target.lower()}" if tau is None else f"eval_{target.lower()}_{tau}"
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", kind, "--target", target]
    if tau is not None:
        command.extend(["--tau", str(tau)])
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    log = RESULTS / f"{name}.log"
    print(f"Starting {name} on GPU {gpu}", flush=True)
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError(f"{name} failed on GPU {gpu}. See {log}")
    print(f"Completed {name} on GPU {gpu}", flush=True)




def aggregate():
    rows = []
    jobs = {}
    timelines = {}
    for target in TARGETS:
        for tau in TAUS:
            job = json.loads((RESULTS / f"job_{target.lower()}_{tau}.json").read_text(encoding="utf-8"))
            jobs[f"{target}_{tau}"] = job
            rows.extend(job["metrics"])
            rows.append({**jobs[f"{target}_1"]["oracle"], "tau": tau})
            if tau == 24:
                timelines[target] = job["timeline"]
    with (RESULTS / "gas_baselines_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], "oracle_source"])
        writer.writeheader()
        writer.writerows(rows)
    save_json(RESULTS / "gas_baselines_summary.json", {
        "protocol": {
            "label_release": "Score t, then deliver t-tau. It can first affect prediction t+1.",
            "window_rows": 200, "include_short_final_window": True,
            "worst_window_count": "ceil(0.10 * window_count)",
            "latency": "Wall time for batch-one GPU prediction plus online update; inputs are already on GPU.",
            "oracle": "Choose Naive or tuned EWMA on tau=1 validation; reuse its tau=1 test run.",
            "gas_turbine_split_rows": {"train": 15039, "validation": 3576, "test": 18118},
            "train_windows_after_warmup": 15016,
        },
        "metrics": rows,
        "validation_tuning": {name: job["validation_rmse"] for name, job in jobs.items()},
        "training": {target: jobs[f"{target}_1"]["training"] for target in TARGETS},
        "evaluation_gpus": {name: job["gpu"] for name, job in jobs.items()},
        "timeline_tau24": timelines,
    })
    print(f"gas baselines complete: {len(rows)} rows written to {RESULTS}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse checkpoints and jobs from an interrupted gas baselines run")
    parser.add_argument("--worker", choices=("train", "eval"), help=argparse.SUPPRESS)
    parser.add_argument("--target", choices=TARGETS, help=argparse.SUPPRESS)
    parser.add_argument("--tau", type=int, choices=TAUS, help=argparse.SUPPRESS)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.worker, args.target, args.tau)
        return

    with ThreadPoolExecutor(max_workers=min(2, len(args.gpu_ids))) as pool:
        training = [pool.submit(run_gpu, "train", target, args.gpu_ids[i % len(args.gpu_ids)]) for i, target in enumerate(TARGETS)
                    if not args.resume or not ((CHECKPOINTS / "gas_baselines") / f"base_gru_{target.lower()}.pt").is_file()]
        for future in training:
            future.result()

    jobs = Queue()
    for tau in TAUS:
        for target in TARGETS:
            if not args.resume or not (RESULTS / f"job_{target.lower()}_{tau}.json").is_file():
                jobs.put((target, tau))

    def run_queue(gpu):
        while True:
            try:
                target, tau = jobs.get_nowait()
            except Empty:
                break
            run_gpu("eval", target, gpu, tau)

    with ThreadPoolExecutor(max_workers=len(args.gpu_ids)) as pool:
        evaluation = [pool.submit(run_queue, gpu) for gpu in args.gpu_ids]
        for future in evaluation:
            future.result()
    aggregate()


if __name__ == "__main__":
    main()
