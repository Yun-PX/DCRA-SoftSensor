"""Delayed risk aggregation and causal post-macro local correction."""

from collections import deque
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from dcra.methods.baselines.ridge import DelayedRidge


EXPERTS = ("null", "loc", "fast", "med", "slow")
RLS_DEFAULTS = ((.975, 2.), (.993, 5.), (.9985, 25.))
SENSITIVITY = np.array([0., 1., .8, .4, .1])
LOCAL_BETA = .35
RMS_BETA = .02
MEMORY = 48
KERNEL_BW = .25
MICRO_TRAJ = .3
RIDGE_INTERCEPT_RATIO = .05


@dataclass(frozen=True)
class Parameters:
    eta: float = 8.
    kappa_lev: float = .8
    kappa_traj: float = .5
    gamma_risk: float = .97
    micro: bool = True


UNIVERSAL = Parameters()
GRID = tuple(Parameters(eta, lev, traj) for eta, lev, traj in product((4., 8., 16.), (0., .5, 1.5, 3.), (0., .3, .8, 1.5)))


def configurations(calibrated):
    return {"TrajHedge_MS": calibrated}


class TrajHedgeMS:
    """Run independent controllers with shared experts and shared local geometry."""

    def __init__(self, parameters, x, clock, tau):
        self.x, self.clock = x, clock
        self.log_tau = np.log1p(tau)
        self.eta = np.array([p.eta for p in parameters])[:, None]
        self.lev = np.array([p.kappa_lev for p in parameters])[:, None]
        self.traj = np.array([p.kappa_traj for p in parameters])[:, None]
        self.gamma = np.array([p.gamma_risk for p in parameters])[:, None]
        self.micro = np.array([p.micro for p in parameters], dtype=bool)
        self.use_leverage = bool(np.any(self.lev))
        self.use_trajectory = bool(np.any(self.traj))
        self.use_micro = bool(self.micro.any())
        self.rls = [DelayedRidge(lam, rho, intercept_ratio=RIDGE_INTERCEPT_RATIO) for lam, rho in RLS_DEFAULTS]
        self.loc = 0.
        self.sigma2 = 0.
        self.risk = np.zeros((len(parameters), len(EXPERTS)))
        self.pending = deque()
        self.span = tau + 2
        if self.use_trajectory:
            self.end = np.maximum(0, np.searchsorted(clock, clock - tau, side="right") - 1)
            self.path = np.zeros(self.span)
            self.directions = np.empty((self.span, 64))
            self.path_total = 0.
        if self.use_micro:
            self.anchors = np.empty(MEMORY, dtype=np.int64)
            self.anchor_hidden = np.empty((MEMORY, 64))
            self.post_macro = np.empty((MEMORY, len(parameters)))
            self.cov = np.zeros(len(parameters))
            self.var = np.zeros(len(parameters))
        self.root_width = np.sqrt(x.shape[1])
        self.arrived = 0

    def predict(self, t, hidden):
        vector = self.current_augmented = np.empty(65)
        vector[:64], vector[-1] = hidden, 1.
        e = np.array([0., self.loc, *(vector @ model.w for model in self.rls)])
        normalized = hidden / max(1e-12, np.linalg.norm(hidden)) if self.use_trajectory or self.use_micro else None
        impact = 0.
        if self.use_trajectory:
            start = self.end[t]
            self.path_total += np.linalg.norm(self.x[t] - self.x[t - 1]) if t else 0.
            self.path[t % self.span] = self.path_total
            self.directions[t % self.span] = normalized
            shift_x = np.linalg.norm(self.x[t] - self.x[start]) / self.root_width
            shift_path = (self.path_total - self.path[start % self.span]) / (max(1, t - start) * self.root_width)
            shift_h = 1. - np.clip(normalized @ self.directions[start % self.span], -1., 1.)
            impact = .5 * shift_x + .3 * shift_path + .2 * shift_h
        leverage = np.zeros(len(EXPERTS))
        if self.use_leverage:
            leverage[2:] = [model.leverage(vector) for model in self.rls]
        logits = -self.eta * self.risk
        if self.use_leverage:
            logits -= self.lev * np.log1p(leverage)
        if self.use_trajectory:
            logits -= self.traj * SENSITIVITY * self.log_tau * impact
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        macro = weights @ e
        if not self.use_micro:
            self.pending.append((t, vector, e, None))
            return macro, weights, np.zeros(len(weights)), impact

        size = min(self.arrived, MEMORY)
        if size:
            anchors = self.anchors[:size]
            direction_delta = self.anchor_hidden[:size] - normalized
            state_dist2 = np.einsum("ij,ij->i", direction_delta, direction_delta)
            sensor_dist = np.linalg.norm(self.x[anchors] - self.x[t], axis=1) / self.root_width
            lag = self.clock[t] - self.clock[anchors]
            score = -state_dist2 / (2. * KERNEL_BW ** 2) - .1 * np.log1p(lag) - MICRO_TRAJ * sensor_dist
            omega = np.exp(score - score.max())
            candidate = (omega @ self.post_macro[:size]) / omega.sum()
        else:
            candidate = np.zeros(len(weights))
        self.pending.append((t, vector, e, (normalized, macro, candidate)))
        beta = np.clip(self.cov / (self.var + .1 * self.sigma2 + 1e-8), 0., 1.) * self.micro
        return macro + beta * candidate, weights, beta, impact

    def on_label_arrive(self, t, error):
        if t != self.arrived:
            raise RuntimeError(f"Expected label {self.arrived}, got {t}")
        original, augmented, expert_prediction, local = self.pending.popleft()
        if original != t:
            raise RuntimeError(f"Label {t} does not match the pending observation {original}")
        self.sigma2 = ((1. - RMS_BETA) * self.sigma2 + RMS_BETA * error ** 2) if t else error ** 2
        losses = (error - expert_prediction) ** 2 / (self.sigma2 + 1e-8)
        self.risk *= self.gamma
        self.risk += (1. - self.gamma) * losses
        if self.use_micro:
            normalized, macro, issued_candidate = local
            residual = error - macro
            self.cov += RMS_BETA * (residual * issued_candidate - self.cov)
            self.var += RMS_BETA * (issued_candidate ** 2 - self.var)
            slot = t % MEMORY
            self.anchors[slot] = t
            self.anchor_hidden[slot] = normalized
            self.post_macro[slot] = residual
        self.loc += LOCAL_BETA * (error - self.loc)
        for expert in self.rls:
            expert.update(augmented, error)
        self.arrived += 1
        return augmented


def replay(read_backbone, x, read_error, tau, parameters, *, consume, clock=None, reference=None):
    """Predict and score before delivering labels that are due at this timestamp."""
    n = len(x)
    now = np.arange(n) if clock is None else np.asarray(clock)
    if tau < 1 or now.shape != (n,) or not (np.diff(now) > 0).all():
        raise ValueError("Expected positive delay and a strictly increasing observation clock")
    cutoff = now - tau
    before = np.searchsorted(now, cutoff, side="left")
    after = np.searchsorted(now, cutoff, side="right")
    model = TrajHedgeMS(parameters, x, now, tau)
    pending_frozen = deque()

    def release(limit):
        while model.arrived < limit:
            i = model.arrived
            error = read_error(i, pending_frozen.popleft())
            augmented = model.on_label_arrive(i, error)
            if reference is not None:
                reference.update(augmented, error)

    for t in range(n):
        release(before[t])
        hidden, frozen = read_backbone(t)
        pending_frozen.append(frozen)
        correction, weights, beta, impact = model.predict(t, hidden)
        ref = None if reference is None else frozen + model.current_augmented @ reference.w
        consume(t, frozen, correction, weights, beta, impact, ref)
        release(after[t])
