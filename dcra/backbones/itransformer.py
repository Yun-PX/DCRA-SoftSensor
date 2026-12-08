"""Frozen backbone used in the transfer experiment."""
import torch
from torch import nn
from torch.nn import functional as F


class InvertedTransformer(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.embedding = nn.Linear(24, 64)
        self.variate = nn.Parameter(torch.zeros(1, features, 64))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=.1, batch_first=True, activation="gelu"
        ), num_layers=2, enable_nested_tensor=False)
        self.pool = nn.Linear(64, 64)
        self.head = nn.Linear(64, 1)

    def encode(self, windows):
        tokens = self.embedding(windows.transpose(1, 2)) + self.variate
        return self.pool(self.encoder(tokens).mean(1)).tanh()

    def forward(self, windows):
        return self.head(self.encode(windows)).squeeze(-1)

