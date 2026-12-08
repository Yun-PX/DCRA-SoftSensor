"""Dimension-independent diagnostics, convex gating, and causal shared replay."""

from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from dcra.methods._multiscale import MultiScaleBases


FEATURES = ("log_delay", "anchor_min_distance", "x_endpoint_rms", "x_endpoint_max", "x_mean_step_length",
            "x_origin_rms", "x_norm_change", "h_cosine_shift", "h_endpoint_rms", "log_fast_leverage",
            "log_slow_leverage", "fast_slow_disagreement", "loc_slow_disagreement", "anchor_slow_disagreement",
            "log_residual_rms")
BASES = ("null", "loc", "anchor", "fast", "slow")
VARIANTS = {"TrajGate_MS": (tuple(range(15)), (0, 1, 2, 3, 4))}


class TrajGate(nn.Module):
    def __init__(self, inputs=15, outputs=5):
        super().__init__()
        self.logits = nn.Sequential(nn.Linear(inputs, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(.1),
                                    nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, outputs))

    def forward(self, diagnostics):
        return torch.softmax(self.logits(diagnostics), dim=-1)


class Trajectory:
    def __init__(self, x, clock, tau):
        self.x = x
        self.endpoint = np.maximum(0, np.searchsorted(clock, clock - tau, side="right") - 1)
        self.vector = np.zeros((len(x) + 1, x.shape[1]))
        self.energy = np.zeros(len(x) + 1)
        self.step = np.zeros(len(x) + 1)
        self.width = x.shape[1]
        self.root_width = np.sqrt(self.width)

    def advance(self, t, hidden, normalized):
        x = self.x[t]
        end = self.endpoint[t]
        if end > t:
            raise RuntimeError("A trajectory endpoint is in the future")
        origin = self.x[end]
        energy = x @ x
        self.vector[t + 1] = self.vector[t] + x
        self.energy[t + 1] = self.energy[t] + energy
        self.step[t + 1] = self.step[t] + (np.linalg.norm(x - self.x[t - 1]) if t else 0.)
        difference = x - origin
        count = max(1, t - end)
        sum_x = self.vector[t + 1] - self.vector[end + 1]
        sum_energy = self.energy[t + 1] - self.energy[end + 1]
        origin_energy = origin @ origin
        relative_variance = max(0., sum_energy - 2 * (sum_x @ origin) + (t - end) * origin_energy) / (count * self.width)
        cosine = np.clip(normalized[t] @ normalized[end], -1., 1.)
        return (np.linalg.norm(difference) / self.root_width, np.max(np.abs(difference)),
                (self.step[t + 1] - self.step[end + 1]) / (count * self.root_width), np.sqrt(relative_variance),
                abs(np.sqrt(energy) - np.sqrt(origin_energy)) / self.root_width,
                1 - cosine, np.linalg.norm(hidden[t] - hidden[end]) / 8.)


def replay(read_backbone, bridge, delayed_error, count, tau, *, clock=None, consume, reference=None):
    """Read current X/h, score, and update strictly in label-availability order."""
    now = np.arange(count) if clock is None else np.asarray(clock)
    if now.shape != (count,) or not (np.diff(now) > 0).all():
        raise ValueError("Expected a strictly ordered clock")
    cutoff = now - tau
    before = np.searchsorted(now, cutoff, side="left")
    after = np.searchsorted(now, cutoff, side="right")
    motion = Trajectory(bridge, now, tau)
    bases = MultiScaleBases()
    augmented = np.empty((count, 65), dtype=np.float64)
    augmented[:, -1] = 1.
    hidden = augmented[:, :64]
    normalized = np.empty_like(hidden)
    frozen = np.empty(count)
    log_delay = np.log1p(tau)
    released = 0
    common_ns = trajectory_ns = diagnostics_ns = 0

    def release(limit):
        nonlocal released, common_ns
        while released < limit:
            start = perf_counter_ns()
            i = released
            error = delayed_error(i, frozen[i])
            released += 1
            common_ns += perf_counter_ns() - start
            bases.update(augmented[i], normalized[i], error, now[i])
            if reference is not None:
                reference.update(augmented[i], error)

    for t in range(count):
        release(before[t])
        start = perf_counter_ns()
        hidden[t], frozen[t] = read_backbone(t)
        normalized[t] = hidden[t] / max(1e-12, np.linalg.norm(hidden[t]))
        common_ns += perf_counter_ns() - start
        values, distance, fast, slow, rms = bases.predict(augmented[t], normalized[t], now[t])
        start = perf_counter_ns()
        shift = motion.advance(t, hidden, normalized)
        trajectory_ns += perf_counter_ns() - start
        start = perf_counter_ns()
        u = np.array((log_delay, distance, *shift, np.log1p(fast), np.log1p(slow),
                      abs(values[3] - values[4]), abs(values[1] - values[4]), abs(values[2] - values[4]),
                      np.log1p(rms)), dtype=np.float32)
        diagnostics_ns += perf_counter_ns() - start
        reference_prediction = None if reference is None else frozen[t] + augmented[t] @ reference.w
        consume(t, u, values, frozen[t], reference_prediction)
        release(after[t])
    return {name: elapsed / (count * 1e6) for name, elapsed in {
        **bases.elapsed, "common": common_ns, "trajectory": trajectory_ns, "diagnostics": diagnostics_ns,
    }.items()}


class GraphBackbone:
    def __init__(self, frozen, sequences):
        self.sequences = sequences
        self.input = torch.zeros_like(sequences[0])

        def score():
            h = frozen.encode(self.input.unsqueeze(0))
            return torch.cat((h[0], frozen.head(h).reshape(1)))

        self.graph, self.output = capture(score)

    def __call__(self, t):
        self.input.copy_(self.sequences[t])
        self.graph.replay()
        prediction = self.output.cpu().numpy()
        return prediction[:-1], prediction[-1]


class GraphGate:
    def __init__(self, gate, indexes, mean, std, device):
        self.gate = gate
        self.indexes = np.asarray(indexes)
        self.input = torch.zeros(len(indexes), device=device)
        self.mean = torch.as_tensor(mean[self.indexes], dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std[self.indexes], dtype=torch.float32, device=device)
        self.graph, self.output = capture(lambda: self.gate(((self.input - self.mean) / self.std).clamp(-5., 5.)))

    def __call__(self, features):
        self.input.copy_(torch.from_numpy(features[self.indexes]))
        self.graph.replay()
        return self.output.cpu().numpy()


@torch.no_grad()
def capture(score):
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            score()
    warm.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = score()
    return graph, captured
