"""Five closed-form residual experts with causal excess hazard and optional SG."""

from collections import deque
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.special import softmax

from dcra.data.stream import due_limits
from dcra.methods.base import BaseAdapter
from dcra.methods._six_experts import BlindWindow, Moments, excess, steady_seed
from dcra.paths import ROOT
import yaml
from dcra.methods.baselines.ridge import DelayedRidge


with (ROOT / "configs/dcra.yaml").open(encoding="utf-8") as handle:
    SETTINGS = yaml.safe_load(handle)

EXPERTS = tuple(SETTINGS["experts"])
SENSITIVITY = np.asarray(SETTINGS["trajectory_sensitivity"])
STALENESS = np.asarray(SETTINGS["staleness"])
RIDGES = tuple(map(tuple, SETTINGS["rls_forgetting_and_ridge"]))
GAMMA = SETTINGS["risk_discount"]
DELTA = SETTINGS["hazard_threshold"]
LOCAL_BETA = SETTINGS["local_beta"]


@dataclass(frozen=True)
class Parameters:
    eta: float
    kappa_lev: float
    kappa_traj: float


UNIVERSAL = Parameters(**SETTINGS["fixed"])
GRID = tuple(Parameters(*p) for p in product(*(SETTINGS["calibration"][k] for k in ("eta", "kappa_lev", "kappa_traj"))))


def variants(p):
    return {
        "DCRA w/o Hazard": replace(p, kappa_lev=0., kappa_traj=0.),
        "DCRA w/o Traj.": replace(p, kappa_traj=0.),
        "DCRA w/o Lev.": replace(p, kappa_lev=0.),
        "DCRA": p,
        "DCRA-SG": p,
        "DCRA-Fixed": UNIVERSAL,
    }


def mix(expert, risk, hazards, tau, params):
    logits = -params.eta * risk
    if params.kappa_lev:
        logits[..., 2:] -= params.kappa_lev * hazards[..., 1:]
    if params.kappa_traj:
        logits -= params.kappa_traj * (1. + .5 * np.log1p(tau)) * hazards[..., :1] * SENSITIVITY
    weights = softmax(logits, axis=-1)
    return np.sum(weights * expert, axis=-1), weights


class ExpertBank:
    def __init__(self, width, *, sg=False):
        self.sg = sg
        self.ridges = tuple(DelayedRidge(lam, rho, width + 1, intercept_ratio=SETTINGS["rls_intercept_ratio"]) for lam, rho in RIDGES)
        self.loc = self.sigma2 = 0.
        self.risk = np.zeros(5)
        self.arrivals = 0

    def predict(self, vector, leverage):
        issued = np.array([0., self.loc, *(m.w @ vector for m in self.ridges)])
        log_lev = np.log1p([m.leverage(vector) for m in self.ridges]) if leverage else (0., 0., 0.)
        return issued, log_lev

    def update(self, vector, error, issued, trajectory_hazard):
        self.sigma2 = GAMMA * self.sigma2 + (1. - GAMMA) * error ** 2 if self.arrivals else error ** 2
        self.risk *= GAMMA
        self.risk += (1. - GAMMA) * (error - issued) ** 2 / (self.sigma2 + 1e-8)
        if self.sg and trajectory_hazard > 0.:
            weights = 1. / (1. + STALENESS * trajectory_hazard)
            self.loc += LOCAL_BETA * weights[0] * (error - self.loc)
            for solver, weight in zip(self.ridges[:2], weights[1:3]):
                root = np.sqrt(weight)
                solver.update(root * vector, root * error)
            self.ridges[2].update(vector, error)
        else:
            self.loc += LOCAL_BETA * (error - self.loc)
            for solver in self.ridges:
                solver.update(vector, error)
        self.arrivals += 1


class DCRAAdapter(BaseAdapter):
    """Five-expert state with issued predictions retained until label release."""

    def __init__(self, width, use_lev=True, sg=False):
        self.width = width
        self.use_lev = use_lev
        self.bank = ExpertBank(width, sg=sg)
        self.pending = deque()

    def predict(self, index, features):
        vector = np.empty(self.width + 1, dtype=np.float64)
        vector[:-1], vector[-1] = features, 1.
        issued, log_lev = self.bank.predict(vector, self.use_lev)
        self.pending.append((index, vector, issued))
        return issued, log_lev

    def observe(self, index, label):
        issued_index, vector, issued = self.pending.popleft()
        if issued_index != index or index != self.bank.arrivals:
            raise RuntimeError("Misaligned delayed feedback")
        residual, trajectory_hazard = label
        self.bank.update(vector, residual, issued, trajectory_hazard)


def replay(read_backbone, x, read_error, tau, width, *, consume, clock=None, use_lev=True,
           use_traj=True, sg=False, seed=None, seed_at=None):
    """Use the latest observed hazard for overdue labels and the current hazard at equal clock."""
    now, before, after = due_limits(len(x), tau, clock)
    adapter = DCRAAdapter(width, use_lev, sg)
    window = BlindWindow(x, now, tau, width) if use_traj or sg else None
    moments = Moments(None if seed_at is not None else seed) if window is not None or use_lev else None
    pending_baselines = deque()
    hazard = np.zeros(4)

    def release(limit):
        while adapter.bank.arrivals < limit:
            i = adapter.bank.arrivals
            adapter.observe(i, (read_error(i, pending_baselines.popleft()), hazard[0]))

    for t in range(len(x)):
        release(before[t])
        hidden, baseline = read_backbone(t)
        issued, log_lev = adapter.predict(t, hidden)
        pending_baselines.append(baseline)
        raw = np.zeros(4)
        if window is not None:
            raw[0] = window.observe(t, hidden / max(1e-12, np.linalg.norm(hidden)))
        raw[1:] = log_lev
        if seed_at is not None and t == seed_at:
            moments.reset(seed())
        if moments is not None:
            hazard = excess(moments.observe(raw), DELTA)
        consume(t, baseline, issued, adapter.bank.risk, raw, hazard)
        release(after[t])


def traces(hidden, base, error, x, tau, *, clock=None, sg=False, prefix=None, seed=None):
    n = len(hidden)
    issued, risk, raw, hazards = (np.empty((n, width)) for width in (5, 5, 4, 4))
    selected_seed = seed

    def capture(t, baseline, p, r, features, e):
        issued[t], risk[t], raw[t], hazards[t] = p, r, features, e

    def fit_seed():
        nonlocal selected_seed
        selected_seed = steady_seed(raw[:prefix])
        return selected_seed

    replay(lambda t: (hidden[t], base[t]), x, lambda t, b: error[t], tau, hidden.shape[1],
           clock=clock, consume=capture, sg=sg, seed=fit_seed if prefix is not None else seed,
           seed_at=prefix)
    return issued, risk, hazards, selected_seed


def validate(hidden, base, error, x, delays, clock=None, prefix=None):
    prefix = min(512, max(64, len(error) // 5)) if prefix is None else prefix
    source, seeds = {}, {}
    for tau in delays:
        issued, risk, hazard, seed = traces(hidden, base, error, x, tau, clock=clock, prefix=prefix)
        source[tau] = issued[prefix:], risk[prefix:], hazard[prefix:]
        seeds[str(tau)] = {"normal": seed}
    results = [[float(np.mean((mix(*trace, tau, p)[0] - error[prefix:]) ** 2))
                for tau, trace in source.items()] for p in GRID]
    rank = np.asarray(results).mean(1)
    best = int(rank.argmin())
    parameters = GRID[best]
    sg_mse = []
    for tau in delays:
        issued, risk, hazard, seed = traces(hidden, base, error, x, tau, clock=clock, prefix=prefix, sg=True)
        seeds[str(tau)]["sg"] = seed
        sg_mse.append(float(np.mean((mix(issued[prefix:], risk[prefix:], hazard[prefix:], tau, parameters)[0]
                                     - error[prefix:]) ** 2)))
    return {"parameters": vars(parameters), "seed": seeds, "validation_prefix": prefix,
            "validation_scaled_mse": {"DCRA": results[best], "DCRA-SG": sg_mse,
                                      "Frozen_GRU": [float(np.mean(error[prefix:] ** 2))] * len(delays)},
            "grid": [{"parameters": vars(p), "mse_by_delay": m} for p, m in zip(GRID, results)]}
