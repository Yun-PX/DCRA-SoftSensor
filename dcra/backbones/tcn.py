"""Frozen backbone used in the transfer experiment."""
import torch
from torch import nn
from torch.nn import functional as F


class TCN(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(features if i == 0 else 64, 64, 3, dilation=d)
                                   for i, d in enumerate((1, 2, 4)))
        self.dropout = nn.Dropout(.1)
        self.head = nn.Linear(64, 1)

    def encode(self, windows):
        x = windows.transpose(1, 2).contiguous()
        for layer in self.convs:
            x = self.dropout(F.gelu(layer(F.pad(x, (2 * layer.dilation[0], 0)))))
        return x[:, :, -1]

    def forward(self, windows):
        return self.head(self.encode(windows)).squeeze(-1)

