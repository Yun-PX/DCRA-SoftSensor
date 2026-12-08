"""gas baselines models with fresh online state per stream."""

from copy import deepcopy

import torch
from torch.nn import functional as F


METHODS = ("Frozen_GRU", "Naive_Bias", "EWMA_Bias", "Delayed_OFT", "Oracle_Lag1_Bias")
BETAS = (0.05, 0.1, 0.2, 0.3, 0.5)
LEARNING_RATES = (1e-4, 5e-4, 1e-3, 5e-3)


class FrozenGRU:
    def __init__(self, base, cached_predictions=None):
        self.base = base
        self.cached_predictions = cached_predictions

    def base_prediction(self, x, t):
        if self.cached_predictions is not None:
            return float(self.cached_predictions[t])
        with torch.no_grad():
            return self.base(x.unsqueeze(0)).item()

    def predict_step(self, x, t):
        return self.base_prediction(x, t)

    def on_label_arrive(self, t, x, y):
        pass


class BiasCorrection(FrozenGRU):
    def __init__(self, base, beta, cached_predictions=None):
        super().__init__(base, cached_predictions)
        self.beta = beta
        self.bias = 0.0
        self.pending = {}

    def predict_step(self, x, t):
        base_prediction = self.base_prediction(x, t)
        self.pending[t] = base_prediction
        return base_prediction + self.bias

    def on_label_arrive(self, t, x, y):
        residual = y - self.pending.pop(t)
        self.bias = self.beta * residual + (1.0 - self.beta) * self.bias


class DelayedOFT:
    def __init__(self, base, lr, cached_embeddings=None):
        self.base = base
        self.cached_embeddings = cached_embeddings
        self.head = deepcopy(base.head).requires_grad_(True)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=lr, foreach=False)
        self.pending = {}

    def predict_step(self, x, t):
        with torch.no_grad():
            embedding = (self.cached_embeddings[t:t + 1] if self.cached_embeddings is not None
                         else self.base.encode(x.unsqueeze(0)))
            self.pending[t] = embedding
            return self.head(embedding).item()

    def on_label_arrive(self, t, x, y):
        embedding = self.pending.pop(t)
        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.head(embedding).reshape(())
        loss = F.mse_loss(prediction, prediction.new_tensor(y))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, foreach=False)
        self.optimizer.step()
