"""Run the gas baselines delayed-feedback baselines on Mining and product-GC TEP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
import sys


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import RESULTS, gpu_worker, launch, save_json, write_csv


TASKS = {"mining": ("%_Silica_Concentrate", (1, 3, 6, 12)),
         "tep_e": ("XMEAS(38)", (1, 4, 8, 16, 32))}


def worker(task):
    import numpy as np
    import torch

    from dcra.data.mining import load_mining
    from dcra.data.tep import load_tep
    from dcra.backbones.gru import load_base, train_base
    from dcra.methods.baselines.classical import BETAS, LEARNING_RATES, BiasCorrection, DelayedOFT, FrozenGRU
    from dcra.data.stream import evaluate_stream, summarize

    device = gpu_worker(task)
    target, delays = TASKS[task]
    if task == "mining":
        data, metadata, statistics = load_mining(DATA / "processed/mining_clean.parquet")
        statistics.to_parquet(RESULTS / "mining_hourly_trajectory_stats.parquet", index=False)
    else:
        data, metadata = load_tep(DATA / "raw/tep/python_data_1year.parquet", target)
        print(f"Aligned STATUS switches: {metadata['splits']}", flush=True)
    checkpoint = (CHECKPOINTS / "initial_fits") / f"base_gru_{task}.pt"
    if not checkpoint.is_file():
        train_base(data, target, checkpoint, device)
    base, training = load_base(checkpoint, target, device)
    validation_x = torch.from_numpy(data.validation.sequences).to(device)
    test_x = torch.from_numpy(data.test.sequences).to(device)
    with torch.no_grad():
        embeddings = torch.cat([base.encode(batch) for batch in validation_x.split(256)])
        base_predictions = base.head(embeddings).squeeze(-1).cpu().numpy()
        for x in test_x[:8]:
            base(x.unsqueeze(0)).item()

    def execute(model, split, sequences, tau, *, sync=False):
        return evaluate_stream(model, sequences, split.y_raw, split.y_scaled, tau=tau, y_scaler=data.y_scaler,
                               clock=split.clock, synchronize=torch.cuda.synchronize if sync else None)

    def validation_rmse(model, tau):
        _, errors, _ = execute(model, data.validation, validation_x, tau)
        return float(np.sqrt(errors.mean()))

    rows = []
    tuning = {}
    cached_frozen = None
    for delay in delays:
        beta_scores = {beta: validation_rmse(BiasCorrection(base, beta, base_predictions), delay) for beta in BETAS}
        lr_scores = {lr: validation_rmse(DelayedOFT(base, lr, embeddings), delay) for lr in LEARNING_RATES}
        beta = min(beta_scores, key=beta_scores.get)
        lr = min(lr_scores, key=lr_scores.get)
        tuning[delay] = {"betas": beta_scores, "learning_rates": lr_scores}
        models = (("Frozen_GRU", FrozenGRU(base), None, None), ("Naive_Bias", BiasCorrection(base, 1), None, None),
                  ("EWMA_Bias", BiasCorrection(base, beta), beta, None), ("Delayed_OFT", DelayedOFT(base, lr), None, lr))
        switch = data.test.switch
        if switch is not None:
            post_switch = np.zeros(len(test_x), dtype=bool)
            for start in np.flatnonzero(switch):
                post_switch[start:start + delay] = True
        frozen_windows = None
        for method, model, selected_beta, selected_lr in models:
            if method == "Frozen_GRU" and cached_frozen is not None:
                predictions, errors, latency = cached_frozen
            else:
                predictions, errors, latency = execute(model, data.test, test_x, delay, sync=method == "Delayed_OFT")
            metrics, windows = summarize(data.test.y_raw, predictions, errors, latency, frozen_windows)
            if method == "Frozen_GRU":
                cached_frozen, frozen_windows = (predictions, errors, latency), windows
            switch_rmse = float(np.sqrt(errors[post_switch].mean())) if switch is not None else None
            rows.append({"dataset": "mining" if task == "mining" else "tep", "target": target, "tau": delay,
                         "method": method, "selected_beta": selected_beta, "selected_lr": selected_lr, **metrics,
                         "post_switch_rmse": switch_rmse,
                         "post_switch_rows": int(post_switch.sum()) if switch is not None else None})
            print(f"{task} tau={delay} {method} RMSE={metrics['rmse']:.6f} post-switch={switch_rmse}", flush=True)
    save_json(RESULTS / f"baseline_{task}.json", {"metrics": rows, "metadata": metadata, "training": training, "tuning": tuning})


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--worker", choices=TASKS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.worker)
        return
    pending = Queue()
    for task in ("tep_e", "mining"):
        if not (RESULTS / f"baseline_{task}.json").is_file():
            pending.put(task)

    def run_queue(gpu):
        while True:
            try:
                task = pending.get_nowait()
            except Empty:
                return
            launch(Path(__file__), ["--worker", task], f"baseline_{task}", gpu)

    with ThreadPoolExecutor(max_workers=len(args.gpu_ids)) as pool:
        for outcome in pool.map(run_queue, args.gpu_ids):
            pass
    tasks = {task: json.loads((RESULTS / f"baseline_{task}.json").read_text(encoding="utf-8")) for task in TASKS}
    write_csv(RESULTS / "mining_tep_gas_baselines.csv", [row for item in tasks.values() for row in item["metrics"]])
    save_json(RESULTS / "mining_tep_gas_baselines.json", tasks)


if __name__ == "__main__":
    main()
