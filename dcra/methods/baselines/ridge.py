"""Closed-form exponentially weighted ridge on frozen augmented GRU states."""

import numpy as np
from scipy.linalg.blas import dger
from scipy.linalg.lapack import dposv, dtrtrs


FORGETTING = (0.98, 0.99, 0.995, 0.998, 0.9995)
RIDGES = (0.1, 1.0, 5.0, 20.0, 100.0)


def augment(hidden):
    hidden = np.asarray(hidden, dtype=np.float64)
    return np.concatenate((hidden, np.ones((*hidden.shape[:-1], 1))), axis=-1)


class DelayedRidge:
    def __init__(self, forgetting, ridge, dimension=65, *, intercept_ratio=1.0):
        if not 0 < forgetting <= 1 or ridge <= 0 or intercept_ratio <= 0:
            raise ValueError("Expected positive regularization and a forgetting factor in (0, 1]")
        self.forgetting = forgetting
        self.ridge = ridge
        self.s = np.zeros((dimension, dimension), dtype=np.float64, order="F")
        self.b = np.zeros(dimension, dtype=np.float64)
        self.w = np.zeros(dimension, dtype=np.float64)
        self.diagonal = slice(0, dimension * dimension, dimension + 1)
        self.penalty = np.full(dimension, ridge, dtype=np.float64)
        self.penalty[-1] *= intercept_ratio
        self.factor = np.asfortranarray(np.diag(np.sqrt(self.penalty)))

    def update(self, h, frozen_error):
        self.s *= self.forgetting
        self.s = dger(1.0, h, h, a=self.s, overwrite_a=1)
        self.b *= self.forgetting
        self.b += frozen_error * h
        system = self.s.copy(order="F")
        system.ravel(order="F")[self.diagonal] += self.penalty
        factor, solution, info = dposv(system, self.b, lower=1, overwrite_a=1, overwrite_b=0)
        if info != 0 or not np.isfinite(solution).all():
            raise FloatingPointError(f"Weighted ridge Cholesky failed (LAPACK info={info})")
        self.w = solution
        self.factor = factor

    def leverage(self, h):
        z, info = dtrtrs(self.factor, h[:, None], lower=1)
        if info != 0:
            raise FloatingPointError(f"Ridge triangular solve failed (LAPACK info={info})")
        return float(z[:, 0] @ z[:, 0])


def latest_arrived(length, tau, clock=None):
    """Labels due exactly now are delivered after the prediction."""
    if clock is None:
        return np.maximum(-1, np.arange(length) - tau - 1)
    return np.searchsorted(clock, clock - tau, side="left") - 1


def ridge_weight_path(hidden, frozen_error, forgetting, ridge):
    """State after each arrival, with a leading all-zero state before any arrival."""
    solver = DelayedRidge(forgetting, ridge, hidden.shape[1])
    path = np.zeros((len(hidden) + 1, hidden.shape[1]), dtype=np.float64)
    for index, (h, error) in enumerate(zip(hidden, frozen_error), 1):
        solver.update(h, error)
        path[index] = solver.w
    return path


def ridge_residual_bank(hidden, error, delays, forgetting, ridge, clock=None):
    h = augment(hidden)
    weights = ridge_weight_path(h, error, forgetting, ridge)
    return np.stack([error - np.einsum("ij,ij->i", h, weights[latest_arrived(len(h), tau, clock) + 1])
                     for tau in delays])


def tune_ridge(hidden, error, delays, clock=None):
    h = augment(hidden)
    latest = [latest_arrived(len(h), tau, clock) + 1 for tau in delays]
    candidates = []
    for forgetting in FORGETTING:
        for ridge in RIDGES:
            path = ridge_weight_path(h, error, forgetting, ridge)
            mse = [float(np.mean((error - np.einsum("ij,ij->i", h, path[indices])) ** 2)) for indices in latest]
            candidates.append({"forgetting": forgetting, "ridge": ridge, "mean_mse": float(np.mean(mse)), "mse_by_tau": mse})
    return min(candidates, key=lambda row: row["mean_mse"]), candidates
