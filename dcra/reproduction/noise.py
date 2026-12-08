"""Measure sensitivity to paired Gaussian laboratory-label noise."""

import argparse
from pathlib import Path
import sys

import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from dcra.paths import ROOT, DATA, CHECKPOINTS, RESULTS as OUTPUT_ROOT, HISTORY
from dcra.reproduction.io import gpu_worker, save_json
from dcra.reproduction.prepare_gate import schedule

RESULTS = OUTPUT_ROOT / "benchmark"
DELAYS = {"gas_nox": (12, 24), "tep_selected": (16, 32)}
SEEDS = (42, 43, 44, 45, 46)
LEVELS = (.05, .10)


def run(key, tau, seed, device):
    import numpy as np
    import torch

    from dcra.reproduction.comparator_worker import embed
    from dcra.reproduction.benchmark_worker import (RESIDUAL_FOLDS_DIR, baseline_paths, bh, bh_predictions, get,
                                       jit_estimates, normalize, old_setup, predict_paths, rows_for)
    from dcra.data.preprocess import task_for, test_data
    from dcra.backbones.gru import load_base

    task = task_for(key)
    test, scaler, x, clock, switch = test_data(task)
    base_model, _ = load_base(task.checkpoint, task.target, device)
    hidden, base = embed(base_model, torch.from_numpy(test.sequences).to(device))
    frozen_error = test.y_scaled.astype(np.float64) - base
    prior = old_setup(key)
    previous = get(RESIDUAL_FOLDS_DIR / f"setup_{key}.json")
    calibrated = get(RESULTS / f"calibrated_{key}.json")
    locked = get(RESULTS / "locked_method.json")["method"]
    configurations = bh.variants(bh.Parameters(**calibrated["parameters"]))
    params = {k: configurations[k] for k in ("DCRA w/o Hazard", locked)}
    seeds = calibrated["seed"][str(tau)]
    x = normalize(x, prior)
    schedule_id = tuple(DELAYS).index(key)
    rng = np.random.default_rng(np.random.SeedSequence([seed, schedule_id]))
    noise = rng.standard_normal(len(frozen_error))
    std_physical = float(np.std(test.y_raw, ddof=0))
    sigma_scaled = std_physical / float(scaler.scale_[0])
    levels = (0., *LEVELS) if seed == SEEDS[0] else LEVELS
    errors = frozen_error[:, None] + sigma_scaled * noise[:, None] * np.asarray(levels)
    _, before, _ = bh.due_limits(len(errors), tau, clock)
    jit = prior["sota"]["Delayed_JITL"]["selected"]
    option = (jit["k"], jit["ridge"], jit["mode"])
    jit_values = jit_estimates(hidden, base, errors, before, (option,), device)[option]
    beta, lr = previous["ewma_beta"][str(tau)], previous["oft_lr"][str(tau)]
    rls = tuple(previous["rls_selected"][k] for k in ("forgetting", "ridge"))
    rows = []
    for j, level in enumerate(levels):
        error = errors[:, j]
        paths = baseline_paths(hidden, error, beta, lr, rls)
        pred = {"Frozen_GRU": base, **predict_paths(hidden, base, before, paths), "Delayed_JITL": jit_values[:, j],
                **bh_predictions(hidden, base, error, x, tau, clock, params, seeds)}
        rows.extend(rows_for(pred, test, scaler, switch, {"task": key, "target": task.target, "tau": tau,
                            "backbone": "GRU", "test_rows": len(error), "seed": seed if level else None,
                            "noise_fraction": level, "test_target_std": std_physical, "noise_sigma": level * std_physical}))
        print(f"{key} tau={tau} seed={seed} noise={level:.0%}", flush=True)
    save_json(RESULTS / f"noise_{key}_{tau}_{seed}.json", {"rows": rows, "draw_mean": float(noise.mean()),
                                                           "draw_std": float(noise.std())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--worker", nargs=3, metavar=("TASK", "DELAY", "SEED"))
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        key, tau, seed = args.worker
        run(key, int(tau), int(seed), gpu_worker(f"noise {key}/{tau}/{seed}"))
        return
    schedule([(["--worker", key, str(tau), str(seed)], f"noise_{key}_{tau}_{seed}")
              for key, delays in DELAYS.items() for tau in delays for seed in SEEDS
              if not (RESULTS / f"noise_{key}_{tau}_{seed}.json").is_file()],
             args.gpu_ids, Path(__file__).resolve(), output_dir=RESULTS)


if __name__ == "__main__":
    main()
