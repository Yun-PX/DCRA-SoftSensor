"""Prepare residual folds chronological folds and matched residual banks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys


import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
RESULTS = OUTPUT_ROOT / "residual_folds"
TASKS = ("gas_nox", "gas_co", "mining", "tep_e", "tep_selected")
from dcra.reproduction.io import gpu_worker, save_json


def gpu_queue(jobs, ids, script):
    queue = Queue()
    for arguments, log_name in jobs:
        queue.put((arguments, log_name))

    def gpu_loop(index):
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(index),
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        while True:
            try:
                arguments, name = queue.get_nowait()
            except Empty:
                return
            log = RESULTS / f"{name}.log"
            print(f"Starting {name} on GPU {index}", flush=True)
            with log.open("w", encoding="utf-8") as handle:
                result = subprocess.run([sys.executable, "-u", str(script), *arguments], env=env, cwd=ROOT,
                                        stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{name} on GPU {index} exited {result.returncode}. See {log}")
            print(f"Finished {name} on GPU {index}", flush=True)

    if jobs:
        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
            list(pool.map(gpu_loop, ids))


def adam_path(augmented, frozen_error, lr):
    """Per-arrival FP32 Adam on the last linear head, expressed as weight offsets."""
    import numpy as np

    h = augmented.astype(np.float32, copy=False)
    target = frozen_error.astype(np.float32, copy=False)
    path = np.zeros((len(h) + 1, h.shape[1]), np.float32)
    offset = np.zeros(h.shape[1], np.float32)
    first = np.zeros_like(offset)
    second = np.zeros_like(offset)
    for i, (features, error) in enumerate(zip(h, target), 1):
        gradient = 2.0 * (offset @ features - error) * features
        gradient *= min(1.0, 1.0 / (float(np.linalg.norm(gradient)) + 1e-6))
        first += .1 * (gradient - first)
        second *= .999
        second += .001 * gradient * gradient
        offset -= (lr / (1 - .9 ** i)) * first / (np.sqrt(second) / (1 - .999 ** i) ** .5 + 1e-8)
        path[i] = offset
    return path


def oft_error(augmented, frozen_error, path, eligible):
    import numpy as np

    return frozen_error - np.einsum("ij,ij->i", augmented, path[eligible + 1])


def setup(key):
    import numpy as np
    from scipy.signal import lfilter

    from dcra.data.preprocess import prepare_folds, reference_rows, save_npz, task_for
    from dcra.methods.baselines.ridge import augment, latest_arrived, ridge_residual_bank, tune_ridge
    from dcra.methods.baselines.classical import BETAS, LEARNING_RATES

    task = task_for(key)
    device = gpu_worker(f"setup {key} {task.target}")
    folds, metadata = prepare_folds(task, device)
    choice, grid = tune_ridge(folds["h_validation"], folds["error_validation"], task.delays,
                              folds["clock_validation"] if key == "mining" else None)
    references = {(row["tau"], row["method"]): row for row in reference_rows(task)}
    beta_by_tau, lr_by_tau = {}, {}
    if references:
        for tau in task.delays:
            beta_by_tau[tau] = references[tau, "EWMA_Bias"]["selected_beta"]
            lr_by_tau[tau] = references[tau, "Delayed_OFT"]["selected_lr"]
    else:
        error = folds["error_validation"]
        scale = float(folds["validation_fold_scale"])
        h = augment(folds["h_validation"])
        beta_paths = {beta: np.r_[0., lfilter([beta], [1., beta - 1.], error)] for beta in BETAS}
        adam_paths = {lr: adam_path(h, error / scale, lr) for lr in LEARNING_RATES}
        for tau in task.delays:
            eligible = latest_arrived(len(error), tau)
            beta_by_tau[tau] = min(BETAS, key=lambda beta: np.mean((error - beta_paths[beta][eligible + 1]) ** 2))
            lr_by_tau[tau] = min(LEARNING_RATES, key=lambda lr: np.mean(oft_error(h, error / scale, adam_paths[lr], eligible) ** 2))
    for split in ("train", "validation"):
        error = folds[f"error_{split}"]
        hidden = folds[f"h_{split}"]
        clock = folds[f"clock_{split}"] if key == "mining" else None
        folds[f"base_{split}"] = np.repeat(error[None], len(task.delays), axis=0)
        folds[f"rls_{split}"] = ridge_residual_bank(hidden, error, task.delays, choice["forgetting"], choice["ridge"], clock)
        if task.dataset == "gas":
            scale = float(folds[f"{split}_fold_scale"])
            h = augment(hidden)
            paths = {lr: adam_path(h, error / scale, lr) for lr in set(lr_by_tau.values())}
            folds[f"oft_{split}"] = np.stack([scale * oft_error(h, error / scale, paths[lr_by_tau[tau]],
                                                               latest_arrived(len(h), tau)) for tau in task.delays])
        print(f"{key} OOF {split}: {len(error)} rows, frozen RMSE={np.sqrt(np.mean(error**2)):.6f}, "
              f"post-RLS RMSE across delays={np.sqrt(np.mean(folds[f'rls_{split}']**2, axis=1))}", flush=True)
    save_npz(RESULTS / f"residual_banks_{key}.npz", **folds)
    save_json(RESULTS / f"setup_{key}.json", {"task": key, "target": task.target, "delays": task.delays,
              "data": metadata, "rls_selected": choice, "rls_grid": grid, "ewma_beta": beta_by_tau, "oft_lr": lr_by_tau})
    print(f"{key} selected forgetting={choice['forgetting']}, ridge={choice['ridge']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=TASKS)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        setup(args.worker)
    else:
        jobs = [(["--worker", key], f"prepare_{key}") for key in args.tasks if not (RESULTS / f"setup_{key}.json").exists()]
        gpu_queue(jobs, args.gpu_ids, Path(__file__).resolve())


if __name__ == "__main__":
    main()
