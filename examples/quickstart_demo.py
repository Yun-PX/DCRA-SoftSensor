"""Compare three adapters on a deterministic delayed synthetic stream."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dcra.methods import dcra
from dcra.methods.baselines.ridge import ridge_weight_path, augment


def demo_stream(n=1200):
    rng = np.random.default_rng(42)
    t = np.arange(n)
    hidden = np.column_stack((np.sin(t / 11), np.cos(t / 47), rng.normal(0, .3, n)))
    frozen = .8 * hidden[:, 0] - .5 * hidden[:, 1]
    drift = np.where(t < n // 2, -.7, 1.4) + .25 * np.sin(t / 95)
    y = frozen + drift + rng.normal(0, .08, n)
    return hidden, frozen, y


def predictions(hidden, base, y, tau):
    vectors = augment(hidden)
    residual = y - base
    _, before, _ = dcra.due_limits(len(y), tau)
    path = ridge_weight_path(vectors, residual, .99, 5.)
    issued, risk, hazard, _ = dcra.traces(hidden, base, residual, hidden, tau)
    correction, _ = dcra.mix(issued, risk, hazard, tau, dcra.UNIVERSAL)
    return {"Frozen": base, "Delayed_RLS": base + np.einsum("ij,ij->i", vectors, path[before]),
            "DCRA": base + correction}


def main():
    tau = 24
    hidden, base, y = demo_stream()
    print(f"Delayed drift demo | {len(y)} steps | label delay {tau}")
    for name, predicted in predictions(hidden, base, y, tau).items():
        residual = predicted - y
        print(f"{name:>12}  RMSE={np.sqrt(np.mean(residual ** 2)):.4f}  MAE={np.mean(np.abs(residual)):.4f}")


if __name__ == "__main__":
    main()

