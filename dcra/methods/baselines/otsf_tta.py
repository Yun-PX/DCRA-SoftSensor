"""Frozen-GRU adaptations of JITL, SOLID, TAFAS, Proceed, and ADAPT-Z."""

import numpy as np
from scipy.linalg.lapack import dposv
import torch
from torch import nn

from dcra.methods._six_experts import due_limits


MEMORY = 1000
CONTEXT = 32
JIT_GRID = tuple((k, rho, mode) for k in (32, 64, 128) for rho in (1., 10.)
                 for mode in ("residual", "target"))
SOLID_LR = (1e-3, 5e-3, 1e-2)
TAFAS_LR = (5e-4, 2e-3, 5e-3)
SOTA = ("Delayed_JITL", "SOLID", "TAFAS", "Proceed", "ADAPT_Z")


@torch.no_grad()
def neighborhoods(hidden, before, limit, device, block=384):
    """Retrieve only rows in the available FIFO for each query."""
    states = torch.as_tensor(hidden, device=device)
    norms = states.square().sum(1)
    for start in range(0, len(hidden), block):
        stop = min(start + block, len(hidden))
        bounds = before[start:stop]
        low, high = max(0, int(bounds[0]) - MEMORY), int(bounds[-1])
        if low == high:
            for t in range(start, stop):
                yield t, np.empty(0, dtype=np.int64), np.empty(0)
            continue
        available = torch.as_tensor(bounds, device=device)[:, None]
        candidate = torch.arange(low, high, device=device)[None, :]
        distances = (norms[start:stop, None] + norms[None, low:high]
                     - 2. * (states[start:stop] @ states[low:high].T)).clamp_min_(0.)
        distances.masked_fill_((candidate >= available) | (candidate < available - MEMORY), torch.inf)
        distance, index = distances.topk(min(limit, high - low), largest=False, sorted=True)
        distance, index = distance.cpu().numpy(), index.cpu().numpy() + low
        for row, t in enumerate(range(start, stop)):
            size = min(limit, MEMORY, int(bounds[row]))
            yield t, index[row, :size], distance[row, :size]


class ReleasedMemory:
    """Online GPU search over a FIFO populated explicitly on arrival."""

    def __init__(self, device, limit):
        self.device, self.limit = device, limit
        self.keys = torch.empty((MEMORY, 64), device=device)
        self.norms = torch.empty(MEMORY, device=device)
        self.query = torch.empty(64, device=device)
        self.host = np.empty((MEMORY, 64), dtype=np.float32)
        self.errors = np.empty(MEMORY)
        self.targets = np.empty(MEMORY)
        self.count = 0

    @torch.no_grad()
    def add(self, h, base, target):
        i = self.count % MEMORY
        self.host[i] = h
        self.keys[i].copy_(torch.from_numpy(self.host[i]))
        self.norms[i] = self.keys[i].square().sum()
        self.errors[i], self.targets[i] = target - base, target
        self.count += 1

    @torch.no_grad()
    def neighbors(self, h):
        n = min(MEMORY, self.count)
        self.query.copy_(torch.from_numpy(np.ascontiguousarray(h, dtype=np.float32)))
        dist = (self.query.square().sum() + self.norms[:n] - 2. * (self.keys[:n] @ self.query)).clamp_min_(0.)
        distances, indices = dist.topk(min(n, self.limit), largest=False, sorted=True)
        idx = indices.cpu().numpy()
        return self.host[idx], self.errors[idx], self.targets[idx], distances.cpu().numpy()


def jitl_fit(query, states, distance, response, ridge):
    """Weighted, centered local ridge with an unpenalized intercept."""
    states = np.asarray(states, dtype=np.float64)
    distance = np.asarray(distance, dtype=np.float64)
    y = np.asarray(response, dtype=np.float64)
    bandwidth2 = max(1e-8, float(distance[-1]))
    weights = np.exp(-.5 * distance / bandwidth2)
    weights /= weights.sum()
    x_mean, y_mean = weights @ states, weights @ y
    centered = states - x_mean
    weighted = centered.T * weights
    # Scale normalized kernel weights back to the local sample count.
    system = np.asfortranarray(len(states) * (weighted @ centered))
    system.ravel(order="F")[::states.shape[1] + 1] += ridge
    rhs = len(states) * (weighted @ (y - y_mean))
    _, coefficients, status = dposv(system, rhs, lower=1, overwrite_a=1)
    if status:
        raise FloatingPointError(f"Local ridge Cholesky failed (LAPACK info={status})")
    return y_mean + (query - x_mean) @ coefficients


def solid(query, states, targets, head, bias, lrs):
    """Two clipped full-batch SGD steps on fresh copies of the frozen head."""
    weights = np.broadcast_to(head, (len(lrs), 64)).copy()
    biases = np.full(len(lrs), bias)
    lr = np.asarray(lrs)
    for _ in range(2):
        residual = states @ weights.T + biases - targets[:, None]
        dw = (2. / len(states)) * (residual.T @ states)
        db = 2. * residual.mean(0)
        step = lr / np.maximum(1., np.sqrt(np.sum(dw ** 2, axis=1) + db ** 2))
        weights -= step[:, None] * dw
        biases -= step * db
    return weights @ query + biases


def local_predictions(hidden, base, error, before, jit, solid_lr, head, bias, device):
    predictions = {name: np.repeat(base[:, None], count, axis=1)
                   for name, count in (("Delayed_JITL", len(jit)), ("SOLID", len(solid_lr)))}
    limit = max(CONTEXT, *(k for k, _, _ in jit))
    groups = {}
    for j, (k, ridge, mode) in enumerate(jit):
        groups.setdefault((k, ridge), []).append((j, mode))
    for t, rows, distance in neighborhoods(hidden, before, limit, device):
        if not len(rows):
            continue
        x, y = hidden[rows], base[rows] + error[rows]
        response = np.column_stack((error[rows], y))
        for (k, ridge), entries in groups.items():
            estimate = jitl_fit(hidden[t], x[:k], distance[:k], response[:k], ridge)
            for j, mode in entries:
                predictions["Delayed_JITL"][t, j] = base[t] + estimate[0] if mode == "residual" else estimate[1]
        predictions["SOLID"][t] = solid(hidden[t], x[:CONTEXT], y[:CONTEXT], head, bias, solid_lr)
    return predictions


class TAFAS:
    """Gated calibration with exact analytic gradients and clipped online Adam."""

    def __init__(self, head, lrs):
        self.lr = np.asarray(lrs)[:, None]
        self.params = np.zeros((len(lrs), 195))
        # Nonzero branch seeds keep zero gates trainable while the initial correction is zero.
        self.params[:, :64] = 1.
        self.params[:, 128:192] = head
        self.m, self.v = np.zeros_like(self.params), np.zeros_like(self.params)
        self.step = 0

    def forward(self, h):
        p = self.params
        affine = p[:, :64] * h + p[:, 64:128]
        gh, gy = np.tanh(p[:, 193]), np.tanh(p[:, 194])
        calibrated = h + gh[:, None] * affine
        output = np.einsum("ij,ij->i", p[:, 128:192], calibrated) + p[:, 192]
        return gy * output, affine, calibrated, output, gh, gy

    def predict(self, h, base):
        return base + self.forward(h)[0]

    def update(self, h, error):
        correction, affine, calibrated, output, gh, gy = self.forward(h)
        w = self.params[:, 128:192]
        residual = 2. * (correction - error)
        dx = (residual * gy)[:, None] * w
        grad = np.empty_like(self.params)
        grad[:, 64:128] = dx * gh[:, None]
        grad[:, :64] = grad[:, 64:128] * h
        grad[:, 128:192] = (residual * gy)[:, None] * calibrated
        grad[:, 192] = residual * gy
        grad[:, 193] = np.einsum("ij,ij->i", dx, affine) * (1. - gh ** 2)
        grad[:, 194] = residual * output * (1. - gy ** 2)
        grad /= np.maximum(1., np.linalg.norm(grad, axis=1, keepdims=True))
        self.step += 1
        self.m += .1 * (grad - self.m)
        self.v += .001 * (grad ** 2 - self.v)
        self.params -= (self.lr / (1. - .9 ** self.step)) * self.m / (
            np.sqrt(self.v / (1. - .999 ** self.step)) + 1e-8)


def tafas_predictions(hidden, base, error, before, after, lrs, head):
    model = TAFAS(head, lrs)
    predictions = np.empty((len(base), len(lrs)))
    arrived = 0
    for t, h in enumerate(hidden):
        while arrived < before[t]:
            model.update(hidden[arrived], error[arrived])
            arrived += 1
        predictions[t] = model.predict(h, base[t])
        while arrived < after[t]:
            model.update(hidden[arrived], error[arrived])
            arrived += 1
    return predictions


class OffsetNetwork(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.net = nn.Sequential(nn.Linear(194 if method == "Proceed" else 193, 64), nn.Tanh(),
                                 nn.Linear(64, 65 if method == "Proceed" else 64))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, head):
        offset = self.net(features)
        if self.method == "Proceed":
            return (offset[:, :-1] * features[:, 64:128]).sum(1) + offset[:, -1]
        return (offset * head).sum(1)


def feature_rows(method, hidden, error, tau, before, head):
    """Create features from the last arrived row and its causal gradient history."""
    seen = before > 0
    latest = before[seen] - 1
    now, past = hidden[seen], hidden[latest]
    delay = np.full((len(latest), 1), np.log1p(tau))
    if method == "Proceed":
        return seen, np.column_stack((past, now, now - past, delay, error[latest])).astype(np.float32)
    signed_error = -error[:int(before[-1])]
    smoothed = np.empty(len(signed_error))
    state = 0.
    for t, value in enumerate(signed_error):
        state = .9 * state + .1 * value
        smoothed[t] = state
    return seen, np.column_stack((now, signed_error[latest, None] * head,
                                  smoothed[latest, None] * head, delay)).astype(np.float32)


@torch.no_grad()
def offsets(model, hidden, error, taus, clock, head, device):
    out = []
    head_tensor = torch.as_tensor(head, dtype=torch.float32, device=device)
    for tau in taus:
        _, before, _ = due_limits(len(hidden), tau, clock)
        mask, x = feature_rows(model.method, hidden, error, tau, before, head)
        values = np.zeros(len(hidden))
        values[mask] = model(torch.from_numpy(x).to(device), head_tensor).cpu().numpy()
        out.append(values)
    return out


class OffsetStream:
    """Single-step CPU forward for independent end-to-end latency replay."""

    def __init__(self, model, head, tau):
        self.method = model.method
        self.head = np.asarray(head, dtype=np.float32)
        self.log_delay = np.log1p(tau)
        self.layers = [(layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy())
                       for layer in (model.net[0], model.net[2])]
        self.previous = None
        self.avg = 0.

    def update(self, hidden, error):
        self.previous = hidden, error
        self.avg = .9 * self.avg - .1 * error

    def predict(self, hidden, base):
        if self.previous is None:
            return base
        prev, error = self.previous
        if self.method == "Proceed":
            features = np.concatenate((prev, hidden, hidden - prev, [self.log_delay, error])).astype(np.float32)
        else:
            features = np.concatenate((hidden, -error * self.head, self.avg * self.head, [self.log_delay])).astype(np.float32)
        (first, b1), (last, b2) = self.layers
        offset = last @ np.tanh(first @ features + b1) + b2
        if self.method == "Proceed":
            return base + offset[:-1] @ hidden + offset[-1]
        return base + offset @ self.head
