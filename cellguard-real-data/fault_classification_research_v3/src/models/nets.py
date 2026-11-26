"""Small PyTorch heads. Sequence models consume the real window samples, not a reshaped summary."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _loss(name: str, logits, target, pos_weight=None):
    if name == "bce":
        return nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    if name == "weighted_bce":
        return nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    if name == "focal":
        bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        prob = torch.sigmoid(logits)
        pt = prob * target + (1 - prob) * (1 - target)
        return (bce * (1 - pt).pow(2)).mean()
    if name == "asymmetric":
        prob = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
        clipped = (prob - 0.05).clamp(min=1e-6)
        pos = target * torch.log(prob)
        neg = (1 - target) * (clipped.pow(4)) * torch.log((1 - clipped).clamp(min=1e-6))
        return -(pos + neg).mean()
    raise KeyError(name)


class VectorNet(nn.Module):
    def __init__(self, kind: str, n_in: int, n_out: int):
        super().__init__()
        self.kind = kind
        hidden = 32
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        elif kind == "deep_mlp":
            self.net = nn.Sequential(
                nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out)
            )
        elif kind == "residual_mlp":
            self.inp = nn.Linear(n_in, hidden)
            self.block = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.out = nn.Linear(hidden, n_out)
        elif kind == "layernorm_mlp":
            self.net = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        elif kind == "attention_mlp":
            self.score = nn.Linear(n_in, n_in)
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        elif kind == "branched":
            self.voltage = nn.Sequential(nn.Linear(n_in // 2, hidden), nn.ReLU())
            self.temperature = nn.Sequential(nn.Linear(n_in - n_in // 2, hidden), nn.ReLU())
            self.out = nn.Linear(hidden * 2, n_out)
        else:
            raise KeyError(kind)

    def forward(self, features):
        if self.kind == "residual_mlp":
            hidden = torch.relu(self.inp(features))
            return self.out(hidden + self.block(hidden))
        if self.kind == "attention_mlp":
            weights = torch.softmax(self.score(features), dim=-1)
            return self.net(features * weights)
        if self.kind == "branched":
            half = features.shape[1] // 2
            left = self.voltage(features[:, :half])
            right = self.temperature(features[:, half:])
            return self.out(torch.cat([left, right], dim=-1))
        return self.net(features)


class SequenceNet(nn.Module):
    def __init__(self, kind: str, n_out: int):
        super().__init__()
        self.kind = kind
        if kind == "cnn":
            self.conv = nn.Sequential(nn.Conv1d(8, 16, 3, padding=1), nn.ReLU(), nn.Conv1d(16, 16, 3, padding=1), nn.ReLU())
            self.out = nn.Linear(16, n_out)
        elif kind == "tcn":
            self.conv = nn.Sequential(
                nn.Conv1d(8, 16, 3, padding=1, dilation=1), nn.ReLU(),
                nn.Conv1d(16, 16, 3, padding=2, dilation=2), nn.ReLU(),
            )
            self.out = nn.Linear(16, n_out)
        elif kind in {"gru", "lstm", "cnn_gru"}:
            if kind == "cnn_gru":
                self.conv = nn.Conv1d(8, 16, 3, padding=1)
                self.rnn = nn.GRU(16, 32, batch_first=True)
            elif kind == "gru":
                self.rnn = nn.GRU(8, 32, batch_first=True)
            else:
                self.rnn = nn.LSTM(8, 32, batch_first=True)
            self.out = nn.Linear(32, n_out)
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=32, batch_first=True, dropout=0.0)
            self.proj = nn.Linear(8, 16)
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.out = nn.Linear(16, n_out)
        else:
            raise KeyError(kind)

    def forward(self, sequence):
        if self.kind in {"cnn", "tcn"}:
            hidden = self.conv(sequence.transpose(1, 2))
            return self.out(hidden.mean(dim=-1))
        if self.kind == "cnn_gru":
            hidden = torch.relu(self.conv(sequence.transpose(1, 2))).transpose(1, 2)
            output, _state = self.rnn(hidden)
            return self.out(output[:, -1])
        if self.kind in {"gru", "lstm"}:
            output, _state = self.rnn(sequence)
            return self.out(output[:, -1])
        hidden = self.encoder(self.proj(sequence))
        return self.out(hidden.mean(dim=1))


class CellPool(nn.Module):
    """Shared per-cell encoder. Pooling is mean, max, or a learned attention, never a copied pack label."""

    def __init__(self, n_out: int, pool: str):
        super().__init__()
        self.pool = pool
        self.encoder = nn.Sequential(nn.Linear(8, 16), nn.ReLU())
        self.score = nn.Linear(16, 1)
        self.out = nn.Linear(16, n_out)

    def forward(self, features):
        cells = features.view(features.shape[0], 4, 8)
        hidden = self.encoder(cells)
        if self.pool == "max":
            pooled = hidden.max(dim=1).values
        elif self.pool == "mean":
            pooled = hidden.mean(dim=1)
        else:
            weight = torch.softmax(self.score(hidden).squeeze(-1), dim=-1)
            pooled = (hidden * weight.unsqueeze(-1)).sum(dim=1)
        return self.out(pooled)


def fit_network(kind, train_x, train_y, val_x, val_y, multilabel: bool, loss_name: str = "bce", epochs: int = 8, seed: int = 0, n_out: int | None = None):
    torch.manual_seed(seed)
    if n_out is None:
        if multilabel and np.ndim(train_y) == 2:
            n_out = int(train_y.shape[1])
        elif multilabel:
            n_out = 3
        else:
            n_out = int(np.max(train_y)) + 1
    if kind in {"cnn", "tcn", "gru", "lstm", "cnn_gru", "transformer"}:
        model = SequenceNet(kind, n_out)
    elif kind.startswith("cell_"):
        model = CellPool(n_out, kind.split("_", 1)[1])
    else:
        model = VectorNet(kind, train_x.shape[-1], n_out)
    if loss_name == "ce":
        counts = np.bincount(train_y, minlength=n_out).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        criterion_weight = torch.tensor(weights / weights.mean())
    else:
        positives = train_y.sum(axis=0)
        negatives = len(train_y) - positives
        pos_weight = torch.tensor((negatives / np.maximum(positives, 1.0)).astype(np.float32))
        criterion_weight = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_tensor = torch.tensor(train_x, dtype=torch.float32)
    target = torch.tensor(train_y, dtype=torch.float32 if multilabel else torch.long)
    best_state = None
    best_loss = float("inf")
    patience = 0
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_tensor))
        total = 0.0
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            optimizer.zero_grad()
            logits = model(train_tensor[batch])
            if multilabel or loss_name != "ce":
                loss = _loss(loss_name if multilabel else "bce", logits, target[batch], pos_weight if multilabel else None)
            else:
                loss = nn.functional.cross_entropy(logits, target[batch], weight=criterion_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        history.append(total / max(len(train_tensor), 1))
        model.eval()
        with torch.no_grad():
            val_logits = model(torch.tensor(val_x, dtype=torch.float32))
            val_target = torch.tensor(val_y, dtype=torch.float32 if multilabel else torch.long)
            if multilabel:
                score = float(_loss(loss_name, val_logits, val_target, pos_weight))
            else:
                score = float(nn.functional.cross_entropy(val_logits, val_target))
        if score < best_loss - 1e-4:
            best_loss = score
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 3:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_logits(model, features, batch: int = 512) -> np.ndarray:
    model.eval()
    outputs = []
    tensor = torch.tensor(features, dtype=torch.float32)
    for start in range(0, len(tensor), batch):
        outputs.append(model(tensor[start:start + batch]).numpy())
    return np.vstack(outputs) if outputs else np.zeros((0, 1))
