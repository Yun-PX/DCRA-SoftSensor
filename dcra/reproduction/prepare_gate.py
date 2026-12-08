"""Generate trajectory gate causal OOF basis and diagnostic banks."""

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
RESULTS = OUTPUT_ROOT / "trajectory_gate"
RESIDUAL_FOLDS_DIR = OUTPUT_ROOT / "residual_folds"
TASKS = ("gas_nox", "gas_co", "mining", "tep_e", "tep_selected")


def schedule(jobs, devices, script, *, output_dir=RESULTS):
    queue = Queue()
    for args, log in jobs:
        queue.put((args, log))

    def drain(device):
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(device),
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        while True:
            try:
                args, log = queue.get_nowait()
            except Empty:
                return
            output = output_dir / f"{log}.log"
            print(f"Starting {log} on slot {device}", flush=True)
            with output.open("w", encoding="utf-8") as handle:
                done = subprocess.run([sys.executable, "-u", str(script), *args], cwd=ROOT, env=env,
                                      stdout=handle, stderr=subprocess.STDOUT)
            if done.returncode:
                raise RuntimeError(f"{log} exited {done.returncode}. See {output}")
            print(f"Completed {log} on slot {device}", flush=True)

    if jobs:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(drain, devices))


def simplex(features, target):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import softmax

    x, y = features.reshape(-1, 5).astype(np.float64), target.reshape(-1).astype(np.float64)
    gram = x.T @ x / len(y)
    rhs = x.T @ y / len(y)

    def objective(theta):
        w = softmax(np.r_[theta, 0.])
        residual = gram @ w - rhs
        return float(w @ (residual - rhs)), (2 * w * (residual - (w @ residual)))[:4]

    result = minimize(objective, np.zeros(4), jac=True, method="L-BFGS-B", bounds=[(-25., 25.)] * 4,
                      options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000, "maxls": 50})
    if not result.success:
        raise RuntimeError(f"Static simplex failed to converge: {result.message}")
    return softmax(np.r_[result.x, 0.])


def prepare(key):
    import json
    import numpy as np
    from dcra.reproduction.io import save_json
    from dcra.data.preprocess import save_npz
    from dcra.methods._multiscale import DEFAULTS
    from dcra.methods._trajectory_gate import FEATURES, replay

    path = RESIDUAL_FOLDS_DIR / f"residual_banks_{key}.npz"
    setup = json.loads((RESIDUAL_FOLDS_DIR / f"setup_{key}.json").read_text(encoding="utf-8"))
    delays = setup["delays"]
    outputs = {}
    print(f"{key}: common defaults {DEFAULTS}", flush=True)
    with np.load(path) as arrays:
        origin = arrays["bridge_train"]
        mean, std = origin.mean(0), origin.std(0)
        std[std == 0] = 1.
        scale = float(arrays["scale"])
        outputs.update(bridge_mean=mean, bridge_std=std, y_std=np.array(scale))
        for name in ("train", "validation"):
            x = (arrays[f"bridge_{name}"] - mean) / std
            h = arrays[f"h_{name}"]
            error = arrays[f"error_{name}"] / scale
            clock = arrays[f"clock_{name}"]
            inputs = np.empty((len(delays), len(h), 15), np.float32)
            values = np.empty((len(delays), len(h), 5), np.float32)
            for index, tau in enumerate(delays):
                def record(t, u, e, prediction, reference):
                    inputs[index, t] = u
                    values[index, t] = e

                replay(lambda t: (h[t], 0.), x, lambda t, frozen: error[t], len(h), tau, clock=clock, consume=record)
                print(f"{key} {name} tau={tau} rows={len(h)}", flush=True)
            outputs.update({f"u_{name}": inputs, f"bases_{name}": values,
                            f"target_{name}": np.broadcast_to(error, (len(delays), len(h))).astype(np.float32)})
    signals = outputs["u_train"].reshape(-1, len(FEATURES))
    outputs["mean"] = signals.mean(0, dtype=np.float64)
    outputs["std"] = signals.std(0, dtype=np.float64)
    outputs["std"][outputs["std"] < 1e-10] = 1.
    for name in ("train", "validation"):
        if not (np.isfinite(outputs[f"u_{name}"]).all() and np.isfinite(outputs[f"bases_{name}"]).all()):
            raise FloatingPointError(f"Nonfinite diagnostics in {key} {name}")
    train, target = outputs["bases_train"], outputs["target_train"]
    global_weight = simplex(train, target)
    per_delay = {str(tau): simplex(train[i], target[i]).tolist() for i, tau in enumerate(delays)}
    save_npz(RESULTS / f"oof_multiscale_{key}.npz", **outputs)
    save_json(RESULTS / f"prepared_{key}.json", {"target": setup["target"], "delays": delays,
              "train_rows": len(outputs["u_train"][0]), "validation_rows": len(outputs["u_validation"][0]),
              "features": FEATURES, "defaults": DEFAULTS, "static_global": global_weight.tolist(),
              "static_per_tau": per_delay, "data": setup["data"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=TASKS)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        prepare(args.worker)
    else:
        schedule([(["--worker", key], f"prepare_{key}") for key in TASKS if not (RESULTS / f"prepared_{key}.json").is_file()],
                 range(len(TASKS)), Path(__file__).resolve())


if __name__ == "__main__":
    main()
