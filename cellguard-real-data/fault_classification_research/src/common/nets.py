"""Small networks used by both training and a fresh-process reload."""
from __future__ import annotations

import torch
from torch import nn


class ResidualMLP(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 32)
        self.fc2 = nn.Linear(32, 32)
        self.out = nn.Linear(32, out_dim)

    def forward(self, x):
        hidden = torch.relu(self.fc1(x))
        hidden = torch.relu(self.fc2(hidden) + hidden)
        return self.out(hidden)


class FeatureAttentionMLP(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.score = nn.Linear(dim, dim)
        self.fc = nn.Linear(dim, 32)
        self.out = nn.Linear(32, out_dim)

    def forward(self, x):
        weight = torch.softmax(self.score(x), dim=-1)
        return self.out(torch.relu(self.fc(x * weight)))


class SequenceNet(nn.Module):
    def __init__(self, kind: str, out_dim: int):
        super().__init__()
        self.mode = kind
        if kind == "cnn":
            self.body = nn.Sequential(nn.Conv1d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
            self.out = nn.Linear(16, out_dim)
        elif kind == "tcn":
            self.c1 = nn.Conv1d(8, 16, 3)
            self.c2 = nn.Conv1d(16, 16, 3, dilation=2)
            self.out = nn.Linear(16, out_dim)
        elif kind == "gru":
            self.body = nn.GRU(8, 16, batch_first=True)
            self.out = nn.Linear(16, out_dim)
        elif kind == "lstm":
            self.body = nn.LSTM(8, 16, batch_first=True)
            self.out = nn.Linear(16, out_dim)
        else:
            raise KeyError(kind)

    def forward(self, x):
        if self.mode == "cnn":
            hidden = self.body(x.transpose(1, 2)).squeeze(-1)
        elif self.mode == "tcn":
            hidden = torch.nn.functional.pad(x.transpose(1, 2), (2, 0))
            hidden = torch.relu(self.c1(hidden))
            hidden = torch.nn.functional.pad(hidden, (4, 0))
            hidden = torch.relu(self.c2(hidden))[:, :, -1]
        else:
            hidden = self.body(x)[0][:, -1]
        return self.out(hidden)


def build_net(kind: str, dim: int, out_dim: int) -> nn.Module:
    arch = kind[:-6] if kind.endswith("_focal") else kind
    if arch == "deep_mlp":
        return nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, out_dim))
    if arch == "layernorm_mlp":
        return nn.Sequential(nn.Linear(dim, 32), nn.LayerNorm(32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, out_dim))
    if arch == "residual_mlp":
        return ResidualMLP(dim, out_dim)
    if arch == "feature_attention":
        return FeatureAttentionMLP(dim, out_dim)
    if arch in {"cnn", "tcn", "gru", "lstm"}:
        return SequenceNet(arch, out_dim)
    if arch == "mlp":
        return nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, out_dim))
    raise KeyError(kind)
