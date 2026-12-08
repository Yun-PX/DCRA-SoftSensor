"""Matched B3 training examples and prequential slow/fast prediction for residual folds."""

from collections import deque
from copy import deepcopy
import math
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

from dcra.methods.baselines.ridge import DelayedRidge, latest_arrived
from dcra.methods._trajectory_residual import Inputs, MAX_BRIDGE


class MatchedFold:
    def __init__(self, arrays, split, residual_kind, delays, k, device):
        def tensor(array, dtype=torch.float32):
            return torch.as_tensor(array, dtype=dtype, device=device)

        self.h = tensor(arrays[f"h_{split}"])
        self.x = tensor(arrays[f"bridge_{split}"] / arrays["bridge_scale"])
        self.errors = tensor(arrays[f"{residual_kind}_{split}"] / arrays["scale"])
        clock = arrays[f"clock_{split}"]
        self.clock = tensor(clock - clock[0], torch.int64)
        self.latest = tensor(np.stack([latest_arrived(len(clock), tau, clock) for tau in delays]), torch.int64)
        self.log_delays = torch.log1p(tensor(delays))
        self.anchor_offsets = torch.arange(k, device=device)
        self.path_offsets = torch.arange(MAX_BRIDGE - 1, -1, -1, device=device)

    def batch(self, points, delay_ids):
        latest = self.latest[delay_ids, points]
        indices = latest[:, None] - self.anchor_offsets
        valid = indices >= 0
        indices = indices.clamp_min(0)
        step = points[:, None] - self.path_offsets
        path_valid = (step > latest[:, None]) & (latest[:, None] >= 0)
        path = self.x[step.clamp_min(0)] - self.x[latest.clamp_min(0), None]
        historical = self.h[indices].masked_fill(~valid[..., None], 0)
        residuals = self.errors[delay_ids[:, None], indices].masked_fill(~valid, 0)
        inputs = Inputs(self.h[points], historical, residuals,
                        (self.clock[points, None] - self.clock[indices]).float(), valid,
                        path.masked_fill(~path_valid[..., None], 0), path_valid[..., None], self.log_delays[delay_ids, None])
        return inputs, self.errors[delay_ids, points]


class Stage2Stream:
    def __init__(self, base, gate, *, k, tau, device, bridge_width, solver=None, lr=None, clock=None):
        self.base = base
        self.gate = gate
        self.k = k
        self.tau = tau
        self.clock = None if clock is None else clock - clock[0]
        self.pending = deque(maxlen=tau + 1)
        self.trajectory = deque(maxlen=MAX_BRIDGE)
        self.next_slot = 0
        self.latest = None
        self.head = base.head if lr is None else deepcopy(base.head).requires_grad_(True)
        self.use_oft = lr is not None
        self.optimizer = None if lr is None else torch.optim.Adam(self.head.parameters(), lr=lr, foreach=False)
        self.rls = DelayedRidge(*solver) if solver is not None else None
        self.rls_updates = 0
        self.rls_time_ns = 0
        if gate is not None:
            self.hidden = torch.zeros(1, k, 64, device=device)
            self.residual = torch.zeros(1, k, device=device)
            self.anchors_valid = torch.zeros(1, k, dtype=torch.bool, device=device)
            self.anchor_clocks = torch.zeros(1, k, device=device)
            self.now = torch.zeros((), device=device)
            self.path = torch.zeros(1, MAX_BRIDGE, bridge_width, device=device)
            self.path_valid = torch.zeros(1, MAX_BRIDGE, 1, dtype=torch.bool, device=device)
            self.nominal_log_lag = torch.full((1, 1), math.log1p(tau), device=device)
        if self.rls is not None:
            self.bias_feature = torch.ones(1, device=device)

    def timestamp(self, t):
        return t if self.clock is None else int(self.clock[t])

    @torch.no_grad()
    def prepare(self, sample):
        self.sequence = torch.zeros_like(sample)

        def score():
            hidden = self.base.encode(self.sequence.unsqueeze(0))
            head = self.head(hidden).reshape(1)
            if self.gate is not None:
                inputs = Inputs(hidden, self.hidden, self.residual, (self.now - self.anchor_clocks).clamp_min(0),
                                self.anchors_valid, self.path, self.path_valid, self.nominal_log_lag)
                fast, _ = self.gate(inputs, None)
            else:
                fast = torch.zeros_like(head)
            result = (head, fast) if self.rls is None else (head, fast, hidden[0], self.bias_feature)
            return hidden[0], torch.cat(result)

        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                score()
        warm.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_embedding, self.graph_result = score()

    @torch.no_grad()
    def predict_step(self, x, t):
        sequence, raw = x
        current = self.timestamp(t)
        if self.gate is not None:
            self.trajectory.append(raw)
            self.now.fill_(current)
            if self.latest is not None:
                index, anchor_raw = self.latest
                if self.timestamp(index) >= current - self.tau:
                    raise RuntimeError("Anchor has not yet arrived before this prediction")
                steps = t - index
                if not 1 <= steps <= len(self.trajectory):
                    raise RuntimeError("Blind-window history is outside its allocated buffer")
                self.path.zero_()
                self.path_valid.zero_()
                self.path[0, -steps:] = torch.stack(list(self.trajectory)[-steps:]) - anchor_raw
                self.path_valid[0, -steps:] = True
        self.sequence.copy_(sequence)
        self.graph.replay()
        embedding = self.graph_embedding.clone() if self.gate is not None or self.use_oft else None
        if self.rls is None:
            slow, fast = self.graph_result.tolist()
            frozen = slow
            augmented = None
        else:
            result = self.graph_result.cpu().numpy()
            frozen, fast = map(float, result[:2])
            augmented = result[2:].astype(np.float64)
            slow = frozen + self.rls.w @ augmented
        self.pending.append((t, raw, embedding, augmented, frozen, slow))
        return slow + fast

    def on_label_arrive(self, t, x, y):
        observed, raw, embedding, augmented, frozen, slow = self.pending.popleft()
        if observed != t:
            raise RuntimeError(f"Label for {t} is out of order; next pending sample is {observed}")
        if self.gate is not None:
            slot = self.next_slot
            self.hidden[0, slot].copy_(embedding)
            self.residual[0, slot] = y - slow
            self.anchor_clocks[0, slot] = self.timestamp(t)
            self.anchors_valid[0, slot] = True
            self.latest = (t, raw)
            self.next_slot = (slot + 1) % self.k
        if self.rls is not None:
            start = perf_counter_ns()
            self.rls.update(augmented, y - frozen)
            self.rls_time_ns += perf_counter_ns() - start
            self.rls_updates += 1
        if self.use_oft:
            self.optimizer.zero_grad(set_to_none=True)
            prediction = self.head(embedding).reshape(())
            F.mse_loss(prediction, prediction.new_tensor(y)).backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1., foreach=False)
            self.optimizer.step()
