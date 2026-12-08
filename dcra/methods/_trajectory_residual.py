"""Offline-trained delayed residual propagation with causal streaming state."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


MAX_BRIDGE = 49  # At prediction, the newest arrived label has nominal age tau + 1.


@dataclass(frozen=True)
class Inputs:
    current: torch.Tensor
    historical: torch.Tensor
    residuals: torch.Tensor
    ages: torch.Tensor
    anchors_valid: torch.Tensor
    bridge: torch.Tensor
    bridge_valid: torch.Tensor
    nominal_log_lag: torch.Tensor


class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(131, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, inputs, head_effect):
        residuals = inputs.residuals * inputs.anchors_valid
        mean = residuals.sum(dim=1, keepdim=True) / inputs.anchors_valid.sum(dim=1, keepdim=True).clamp_min(1)
        features = torch.cat((mean, residuals[:, :1], inputs.current,
                              inputs.current - inputs.historical[:, 0], inputs.nominal_log_lag), dim=-1)
        correction = self.network(features).squeeze(-1) * inputs.anchors_valid.any(dim=1)
        return correction, torch.zeros_like(correction)


class TrajProp(nn.Module):
    def __init__(self, bridge, *, feature_space=False, delta=False, input_dim=9):
        super().__init__()
        self.bridge = bridge
        self.feature_space = feature_space
        width = {"B1": input_dim, "B2": 24, "B3": 4 * input_dim}[bridge]
        if bridge == "B2":
            self.bridge_conv = nn.Sequential(nn.Conv1d(input_dim, 12, 3, padding=1), nn.SiLU(),
                                             nn.Conv1d(12, 12, 3, padding=1), nn.SiLU())
        self.state = nn.Sequential(nn.Linear(4 * 64, 32), nn.SiLU())
        self.gate = nn.Linear(32 + width, 2)
        self.null = nn.Linear(64 + width + 1, 1)
        if feature_space:
            self.feature_offset = nn.Sequential(nn.Linear(65, 64), nn.SiLU(), nn.Linear(64, 64))
        self.delta = nn.Sequential(nn.Linear(64 + width + 1, 32), nn.SiLU(), nn.Linear(32, 1)) if delta else None

    def encode_bridge(self, path, valid):
        endpoint = path[:, -1]
        if self.bridge == "B1":
            return endpoint
        if self.bridge == "B2":
            channels = self.bridge_conv(path.transpose(1, 2)).transpose(1, 2)
            average = (channels * valid).sum(1) / valid.sum(1).clamp_min(1)
            maximum = channels.masked_fill(~valid, -torch.inf).amax(1)
            return torch.cat((average, maximum.masked_fill(~valid.any(1), 0)), dim=-1)
        count = valid.sum(1).clamp_min(1)
        mean = path.sum(1) / count
        std = (((path - mean[:, None]).square() * valid).sum(1) / count + 1e-8).sqrt()
        maximum = path.masked_fill(~valid, -torch.inf).amax(1)
        minimum = path.masked_fill(~valid, torch.inf).amin(1)
        span = (maximum - minimum).masked_fill(~valid.any(1), 0)
        return torch.cat((endpoint, mean, std, span), dim=-1)

    def forward(self, inputs, head_effect):
        bridge = self.encode_bridge(inputs.bridge, inputs.bridge_valid)
        current = inputs.current[:, None].expand_as(inputs.historical)
        historical = inputs.historical
        state = self.state(torch.cat((current, historical, current - historical, current * historical), dim=-1))
        expanded = bridge[:, None].expand(-1, state.size(1), -1)
        affinity, decay = self.gate(torch.cat((state, expanded), dim=-1)).unbind(dim=-1)
        logits = affinity - F.softplus(decay) * torch.log1p(inputs.ages)
        logits = logits.masked_fill(~inputs.anchors_valid, -torch.inf)
        context = torch.cat((inputs.current, bridge, inputs.nominal_log_lag), dim=-1)
        weights = torch.softmax(torch.cat((self.null(context), logits), dim=-1), dim=-1)
        null = weights[:, 0]
        active = weights[:, 1:]
        if self.feature_space:
            offsets = self.feature_offset(torch.cat((historical, inputs.residuals[..., None]), dim=-1))
            correction = ((active[..., None] * offsets).sum(dim=1) * head_effect).sum(dim=-1)
        else:
            correction = (active * inputs.residuals).sum(dim=1)
        if self.delta is not None:
            correction = correction + null * self.delta(context).squeeze(-1) * inputs.anchors_valid.any(dim=1)
        return correction, null


def construct(architecture, bridge, delta):
    if architecture == "BlackBox_ResMLP":
        return ResidualMLP()
    return TrajProp(bridge, feature_space=architecture == "TrajProp_Feat", delta=delta)


class OfflineFold:
    def __init__(self, archive, name, device):
        def tensor(key):
            return torch.as_tensor(archive[key], dtype=torch.float32, device=device)

        self.h = tensor(f"h_{name}")
        self.x = tensor(f"x_raw_{name}") / tensor("x_scale")
        self.residual = tensor(f"y_true_{name}") - tensor(f"y_base_{name}")
        self.residual /= tensor("y_scale")
        self.head_effect = tensor(f"head_{name}") / tensor("y_scale")
        self.path_offsets = torch.arange(MAX_BRIDGE - 1, -1, -1, device=device)

    def batch(self, t, tau, k):
        latest = t - tau - 1
        indices = latest[:, None] - torch.arange(k, device=t.device)
        valid = indices >= 0
        indices = indices.clamp_min(0)
        positions = t[:, None] - self.path_offsets
        path_valid = (positions > latest[:, None]) & (latest[:, None] >= 0)
        path = self.x[positions.clamp_min(0)] - self.x[latest.clamp_min(0), None]
        return Inputs(self.h[t], self.h[indices], self.residual[indices],
                      (t[:, None] - indices).float(), valid, path * path_valid[..., None],
                      path_valid[..., None], torch.log1p(tau.float())[:, None])


class StreamingTrajProp:
    def __init__(self, base, model, k, tau, residual_to_base, *, lr=None, trace_length=0):
        self.base = base
        self.model = model
        self.tau = tau
        self.buffer = deque(maxlen=k)
        self.pending = deque(maxlen=tau + 1)
        self.raw_bridge = deque(maxlen=MAX_BRIDGE)
        self.residual_to_base = residual_to_base
        self.head_effect = base.head.weight.detach().reshape(-1) / residual_to_base
        self.lag_input = self.head_effect.new_tensor([[math.log1p(tau)]])
        self.ages = torch.arange(tau + 1, tau + k + 1, dtype=torch.float32, device=self.head_effect.device)[None]
        self.valid = torch.ones((1, k), dtype=torch.bool, device=self.head_effect.device)
        self.path_valid = torch.arange(MAX_BRIDGE, device=self.head_effect.device) >= MAX_BRIDGE - (tau + 1)
        self.path_valid = self.path_valid.reshape(1, MAX_BRIDGE, 1)
        self.path = self.head_effect.new_zeros((1, MAX_BRIDGE, 9))
        self.graph = None
        self.head = None
        self.null_trace = [1.0] * trace_length
        if lr is not None:
            self.head = deepcopy(base.head).requires_grad_(True)
            self.optimizer = torch.optim.Adam(self.head.parameters(), lr=lr, foreach=False)

    @torch.no_grad()
    def prepare_gpu_replay(self, sample_sequence):
        """Capture fixed-shape steady-state prediction. Buffer updates stay event-driven."""
        self.graph_sequence = torch.zeros_like(sample_sequence)
        self.graph_anchors = self.head_effect.new_zeros((1, self.valid.size(1), 64))
        self.graph_residuals = self.head_effect.new_zeros(self.valid.shape)

        def score():
            hidden = self.base.encode(self.graph_sequence.unsqueeze(0))
            output = (self.head if self.head is not None else self.base.head)(hidden).reshape(())
            inputs = Inputs(hidden, self.graph_anchors, self.graph_residuals, self.ages, self.valid,
                            self.path, self.path_valid, self.lag_input)
            correction, null = self.model(inputs, self.head_effect)
            return hidden, torch.stack((output, correction[0], null[0]))

        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                score()
        warm.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.graph_hidden, self.graph_result = score()
        self.graph = graph

    @torch.no_grad()
    def predict_step(self, x, t):
        sequence, raw = x
        self.raw_bridge.append(raw)
        if not self.buffer:
            hidden = self.base.encode(sequence.unsqueeze(0))
            output = (self.head if self.head is not None else self.base.head)(hidden).reshape(())
            base_prediction = output.item()
            self.pending.append((t, raw, hidden[0], base_prediction))
            return base_prediction

        latest, anchor_raw = self.buffer[0][:2]
        if latest != t - self.tau - 1:
            raise RuntimeError(f"Anchor {latest} is outside the prequential release schedule at {t}")
        count = len(self.buffer)
        anchors = torch.stack([anchor[2] for anchor in self.buffer])[None]
        residuals = self.head_effect.new_tensor([[anchor[3] for anchor in self.buffer]])
        if getattr(self.model, "bridge", None) == "B1":
            self.path[:, -1] = raw - anchor_raw
        elif not isinstance(self.model, ResidualMLP):
            raw_path = list(self.raw_bridge)[-(self.tau + 1):]
            self.path[:, -(self.tau + 1):] = torch.stack(raw_path) - anchor_raw
        if self.graph is not None and count == self.valid.size(1):
            self.graph_sequence.copy_(sequence)
            self.graph_anchors.copy_(anchors)
            self.graph_residuals.copy_(residuals)
            self.graph.replay()
            hidden = self.graph_hidden.clone()
            base_prediction, correction, null_value = self.graph_result.tolist()
        else:
            hidden = self.base.encode(sequence.unsqueeze(0))
            output = (self.head if self.head is not None else self.base.head)(hidden).reshape(())
            inputs = Inputs(hidden, anchors, residuals, self.ages[:, :count], self.valid[:, :count],
                            self.path, self.path_valid, self.lag_input)
            correction, null = self.model(inputs, self.head_effect)
            base_prediction, correction, null_value = torch.stack((output, correction[0], null[0])).tolist()
        self.pending.append((t, raw, hidden[0], base_prediction))
        if self.null_trace:
            self.null_trace[t] = null_value
        return base_prediction + correction * self.residual_to_base

    def on_label_arrive(self, t, x, y):
        seen, raw, hidden, original_prediction = self.pending.popleft()
        if seen != t:
            raise RuntimeError(f"Delayed label {t} does not match pending observation {seen}")
        self.buffer.appendleft((t, raw, hidden, (y - original_prediction) / self.residual_to_base))
        if self.head is not None:
            self.optimizer.zero_grad(set_to_none=True)
            prediction = self.head(hidden).reshape(())
            F.mse_loss(prediction, prediction.new_tensor(y)).backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, foreach=False)
            self.optimizer.step()
