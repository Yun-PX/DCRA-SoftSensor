"""Causal six-expert aggregation with excess-only blind-window hazards."""

from collections import deque
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from dcra.data.stream import due_limits
from scipy.special import softmax

from dcra.methods.baselines.ridge import DelayedRidge
from dcra.methods._trajectory_hedge import KERNEL_BW, LOCAL_BETA, MEMORY, RIDGE_INTERCEPT_RATIO, RLS_DEFAULTS


EXPERTS = ("Null", "LocBias", "Anchor", "RLS-Fast", "RLS-Med", "RLS-Slow")
SENSITIVITY = np.array([0., 1., .6, .8, .4, .1])
GAMMA = .99
MOMENT_DECAY = .995


@dataclass(frozen=True)
class Parameters:
    eta: float = 16.
    kappa_lev: float = 1.
    kappa_traj: float = .8
    delta_0: float = .75
    anchor: bool = True
    raw: bool = False


UNIVERSAL = Parameters()
GRID = tuple(Parameters(*p) for p in product((8., 16., 32.), (0., .5, 1.5, 3.),
                                            (0., .5, 1.2, 2.5), (.5, 1.)))


def variants(calibrated):
    return {"DCRA-6B": calibrated, "DCRA-6B w/o Anchor": replace(calibrated, anchor=False)}


def anchor_direction(hidden):
    return hidden / max(1e-12, np.linalg.norm(hidden))


class BlindWindow:
    def __init__(self, x, clock, tau, hidden_width=64):
        self.x = x
        self.start = np.maximum(0, np.searchsorted(clock, clock - tau, side="right") - 1)
        self.paths = np.zeros(tau + 2)
        self.directions = np.zeros((tau + 2, hidden_width))
        self.path = 0.
        self.width = np.sqrt(x.shape[1])

    def observe(self, t, direction):
        if t:
            self.path += np.linalg.norm(self.x[t] - self.x[t - 1])
        slot = t % len(self.paths)
        self.paths[slot], self.directions[slot] = self.path, direction
        start = self.start[t]
        start_slot = start % len(self.paths)
        dx = np.linalg.norm(self.x[t] - self.x[start]) / self.width
        path = (self.path - self.paths[start_slot]) / (max(1, t - start) * self.width)
        dh = 1. - np.clip(direction @ self.directions[start_slot], -1., 1.)
        return .5 * dx + .3 * path + .2 * dh


class Moments:
    def __init__(self, seed=None):
        self.reset(seed)

    def reset(self, seed):
        self.mean = None if seed is None else np.array(seed["mean"], dtype=np.float64)
        self.var = np.zeros(4) if seed is None else np.square(seed["std"])

    def observe(self, values):
        if self.mean is None:
            self.mean = values.copy()
        difference = values - self.mean
        z = difference / (np.sqrt(self.var) + 1e-6)
        self.mean += (1. - MOMENT_DECAY) * difference
        self.var = MOMENT_DECAY * (self.var + (1. - MOMENT_DECAY) * difference ** 2)
        return z


def steady_seed(raw):
    """Use the lower-trajectory half of the earlier validation prefix."""
    eligible = raw[raw[:, 0] <= np.median(raw[:, 0])]
    return {"mean": eligible.mean(0).tolist(), "std": eligible.std(0).tolist(), "rows": len(eligible)}


def excess(z, delta_0):
    return np.clip(z - delta_0, 0., 6.)


def mix(expert, risk, raw, z, tau, params):
    logits = -params.eta * risk
    values = None
    if params.kappa_lev or params.kappa_traj:
        values = raw if params.raw else excess(z, params.delta_0)
    if params.kappa_lev:
        logits[..., 3:] -= params.kappa_lev * values[..., 1:]
    if params.kappa_traj:
        logits -= params.kappa_traj * (1. + .5 * np.log1p(tau)) * values[..., :1] * SENSITIVITY
    if not params.anchor:
        logits[..., 2] = -np.inf
    weights = softmax(logits, axis=-1)
    return np.sum(weights * expert, axis=-1), weights


class ExpertBank:
    def __init__(self, x, clock, tau, *, use_lev, use_traj, use_anchor):
        self.clock = clock
        self.window = BlindWindow(x, clock, tau) if use_traj else None
        self.check_leverage = use_lev
        self.use_anchor = use_anchor
        self.anchor_indices = np.empty(MEMORY, dtype=np.int64)
        self.anchor_hidden = np.empty((MEMORY, 64))
        self.anchor_residual = np.empty(MEMORY)
        self.rls = [DelayedRidge(lam, rho, intercept_ratio=RIDGE_INTERCEPT_RATIO) for lam, rho in RLS_DEFAULTS]
        self.risk = np.zeros(len(EXPERTS))
        self.loc = self.sigma2 = 0.
        self.pending = deque()
        self.arrived = 0

    def predict(self, t, hidden):
        direction = anchor_direction(hidden) if self.use_anchor or self.window is not None else None
        vector = np.empty(65)
        vector[:64], vector[-1] = hidden, 1.
        local = 0.
        if self.use_anchor and self.arrived:
            size = min(self.arrived, MEMORY)
            delta = self.anchor_hidden[:size] - direction
            lag = self.clock[t] - self.clock[self.anchor_indices[:size]]
            affinity = -np.einsum("ij,ij->i", delta, delta) / (2. * KERNEL_BW ** 2) - .1 * np.log1p(lag)
            local = softmax(affinity) @ self.anchor_residual[:size]
        expert = np.array([0., self.loc, local, *(vector @ model.w for model in self.rls)])
        raw = np.zeros(4)
        if self.window is not None:
            raw[0] = self.window.observe(t, direction)
        if self.check_leverage:
            raw[1:] = np.log1p([model.leverage(vector) for model in self.rls])
        self.pending.append((t, vector, direction, expert))
        return expert, raw

    def update(self, t, error):
        original, vector, direction, issued = self.pending.popleft()
        if t != self.arrived or t != original:
            raise RuntimeError(f"Unexpected arrival at {t} (pending observation {original})")
        self.sigma2 = GAMMA * self.sigma2 + (1. - GAMMA) * error ** 2 if t else error ** 2
        self.risk *= GAMMA
        self.risk += (1. - GAMMA) * (error - issued) ** 2 / (self.sigma2 + 1e-8)
        self.loc += LOCAL_BETA * (error - self.loc)
        if self.use_anchor:
            slot = t % MEMORY
            self.anchor_indices[slot], self.anchor_hidden[slot], self.anchor_residual[slot] = t, direction, error
        for model in self.rls:
            model.update(vector, error)
        self.arrived += 1
        return vector


def replay(read_backbone, x, read_error, tau, *, consume, clock=None, configs=(),
           seed=None, seed_at=None, reference=None):
    """Score each issued prediction before same-clock arrivals, also allowing missing hours."""
    now, before, after = due_limits(len(x), tau, clock)
    use_lev = not configs or any(p.kappa_lev for p in configs)
    use_traj = not configs or any(p.kappa_traj for p in configs)
    use_moments = not configs or any(not p.raw and (p.kappa_traj or p.kappa_lev) for p in configs)
    moments = Moments(None if seed_at is not None else seed) if use_moments else None
    bank = ExpertBank(x, now, tau, use_lev=use_lev, use_traj=use_traj,
                      use_anchor=not configs or any(p.anchor for p in configs))
    pending_base = deque()

    def release(limit):
        while bank.arrived < limit:
            t = bank.arrived
            error = read_error(t, pending_base.popleft())
            vector = bank.update(t, error)
            if reference is not None:
                reference.update(vector, error)

    for t in range(len(x)):
        release(before[t])
        hidden, base = read_backbone(t)
        pending_base.append(base)
        expert, raw = bank.predict(t, hidden)
        if seed_at is not None and t == seed_at:
            moments.reset(seed())
        z = moments.observe(raw) if moments is not None else None
        reference_prediction = None if reference is None else base + reference.w[:-1] @ hidden + reference.w[-1]
        consume(t, base, expert, bank.risk, raw, z, reference_prediction)
        release(after[t])
