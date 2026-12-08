"""Tuned SOLID and delayed online ADAPT-Z under the common GRU protocol."""

from collections import deque
from time import perf_counter_ns

import numpy as np
import torch

from dcra.methods._six_experts import due_limits
from dcra.methods.baselines.otsf_tta import CONTEXT, ReleasedMemory, neighborhoods


SOLID_LRS = (.005, .02, .05)
ADAPT_LRS = (.0001, .0005, .002)
INNER_STEPS = 10


@torch.no_grad()
def solid_heads(states, targets, valid, head, bias, lrs):
    """Independently refit copies of the linear head, with fresh Adam moments."""
    n, _, d = states.shape
    weights = torch.cat((head, head.new_tensor([bias]))).expand(n, len(lrs), -1).clone()
    states = torch.cat((states, valid.unsqueeze(-1)), dim=2)
    first, second = torch.zeros_like(weights), torch.zeros_like(weights)
    lr = states.new_tensor(lrs)[None, :, None]
    denominator = valid.sum(1).clamp_min(1)[:, None, None]
    for step in range(1, INNER_STEPS + 1):
        residual = (torch.bmm(states, weights.transpose(1, 2)) - targets[..., None]) * valid[..., None]
        gradient = 2. * torch.bmm(residual.transpose(1, 2), states) / denominator
        gradient /= (torch.linalg.vector_norm(gradient, dim=2, keepdim=True) + 1e-6).clamp_min(1.)
        first.lerp_(gradient, .1)
        second.mul_(.999).addcmul_(gradient, gradient, value=.001)
        weights -= (lr / (1. - .9 ** step)) * first / ((second / (1. - .999 ** step)).sqrt() + 1e-8)
    return weights[..., :d], weights[..., d]


@torch.no_grad()
def solid_predictions(hidden, base, target, before, head, bias, lrs, device, block=512):
    n = len(hidden)
    idx = np.full((n, CONTEXT), n, dtype=np.int64)
    for t, rows, _ in neighborhoods(hidden, before, CONTEXT, device):
        idx[t, :len(rows)] = rows
    states = torch.as_tensor(np.vstack((hidden, np.zeros((1, hidden.shape[1]), dtype=hidden.dtype))), device=device)
    released = torch.as_tensor(np.r_[target, 0.], dtype=states.dtype, device=device)
    frozen_head = torch.as_tensor(head, dtype=states.dtype, device=device)
    prediction = np.repeat(base[:, None], len(lrs), axis=1)
    for start in range(0, n, block):
        stop = min(start + block, n)
        keys = torch.as_tensor(idx[start:stop], device=device)
        w, b = solid_heads(states[keys], released[keys], (keys != n).to(states.dtype), frozen_head, bias, lrs)
        result = (w * states[start:stop, None]).sum(-1).add_(b).cpu().numpy()
        available = before[start:stop] > 0
        prediction[start:stop][available] = result[available]
    return prediction


def solid_head_cpu(query, states, targets, head, bias, lr):
    state = np.column_stack((states, np.ones(len(states))))
    w = np.r_[head, bias]
    m, v = np.zeros_like(w), np.zeros_like(w)
    for step in range(1, INNER_STEPS + 1):
        grad = (2. / len(state)) * ((state @ w - targets) @ state)
        grad /= max(1., np.linalg.norm(grad) + 1e-6)
        m += .1 * (grad - m)
        v += .001 * (grad ** 2 - v)
        w -= (lr / (1. - .9 ** step)) * m / (np.sqrt(v / (1. - .999 ** step)) + 1e-8)
    return w[:-1] @ query + w[-1]


def timed_solid(read_backbone, labels, tau, clock, head, bias, lr, device):
    _, before, after = due_limits(len(labels), tau, clock)
    memory = ReleasedMemory(device, CONTEXT)
    pending = deque()
    estimates = np.empty(len(labels))

    def release(limit):
        while memory.count < limit:
            h, base = pending.popleft()
            memory.add(h, base, labels[memory.count])

    start = perf_counter_ns()
    for t in range(len(labels)):
        release(before[t])
        h, base = read_backbone(t)
        pending.append((h, base))
        if memory.count:
            keys, _, target, _ = memory.neighbors(h)
            estimates[t] = solid_head_cpu(h, keys, target, head, bias, lr)
        else:
            estimates[t] = base
        _ = (estimates[t] - labels[t]) ** 2
        release(after[t])
    return (perf_counter_ns() - start) / (1e6 * len(labels)), estimates


class OnlineAdapter:
    """Apply exact chain-rule gradients to the comparator fits two-layer feature adapter."""

    def __init__(self, model, head, tau, lrs):
        self.head = np.asarray(head, dtype=np.float64)
        self.log_tau = np.log1p(tau)
        self.lrs = np.asarray(lrs, dtype=np.float64)
        self.layers = [np.repeat(parameter.detach().cpu().numpy()[None], len(lrs), axis=0).astype(np.float64)
                       for parameter in (model.net[0].weight, model.net[0].bias, model.net[2].weight, model.net[2].bias)]
        self.first = [np.zeros_like(p) for p in self.layers]
        self.second = [np.zeros_like(p) for p in self.layers]
        self.last_error = self.avg_error = 0.
        self.count = 0

    def features(self, hidden):
        return np.concatenate((hidden, self.last_error * self.head, self.avg_error * self.head, [self.log_tau]))

    def forward(self, features):
        w1, b1, w2, b2 = self.layers
        a = np.tanh(w1 @ features + b1)
        z = (w2 @ a[..., None])[..., 0] + b2
        return a, z @ self.head

    def predict(self, features, base):
        return base + self.forward(features)[1] if self.count else np.full(len(self.lrs), base)

    def update(self, features, error):
        activation, correction = self.forward(features)
        g_out = (2. * (correction - error))[:, None] * self.head
        g_act = np.einsum("li,lij->lj", g_out, self.layers[2]) * (1. - activation ** 2)
        grads = (g_act[..., None] * features, g_act, g_out[..., None] * activation[:, None], g_out)
        l2 = sum((g ** 2).reshape(len(self.lrs), -1).sum(1) for g in grads)
        scale = np.maximum(1., np.sqrt(l2) + 1e-6)
        self.count += 1
        for p, m, v, g in zip(self.layers, self.first, self.second, grads):
            broadcast = (-1,) + (1,) * (p.ndim - 1)
            g /= scale.reshape(broadcast)
            m += .1 * (g - m)
            v += .001 * (g ** 2 - v)
            p -= (self.lrs.reshape(broadcast) / (1. - .9 ** self.count)) * m / (
                np.sqrt(v / (1. - .999 ** self.count)) + 1e-8)
        self.last_error = -error
        self.avg_error = .9 * self.avg_error + .1 * self.last_error


def adapt_replay(model, read_backbone, labels, tau, clock, head, lrs):
    """Feed back one Adam update on the feature vector saved at issuance."""
    _, before, after = due_limits(len(labels), tau, clock)
    adapter = OnlineAdapter(model, head, tau, lrs)
    pending = deque()
    prediction = np.empty((len(labels), len(lrs)))

    def release(limit):
        while adapter.count < limit:
            features, base = pending.popleft()
            adapter.update(features, labels[adapter.count] - base)

    start = perf_counter_ns()
    for t in range(len(labels)):
        release(before[t])
        h, base = read_backbone(t)
        feature = adapter.features(h)
        pending.append((feature, base))
        prediction[t] = adapter.predict(feature, base)
        _ = (prediction[t] - labels[t]) ** 2
        release(after[t])
    return (perf_counter_ns() - start) / (1e6 * len(labels)), prediction
