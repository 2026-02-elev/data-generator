"""New fault classifiers on the frozen 30 s windows. Test is scored only if inner-holdout selection beats the saved baseline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OPT = Path(__file__).resolve().parents[3]
REAL = OPT.parent
sys.path.insert(0, str(OPT / "src"))
sys.path.insert(0, str(REAL))

from common.data import _event_table, load_frame, sample_weights, window_feature_names  # noqa: E402
from run_all import cell_prediction, pack_metrics, public_row, score_runs  # noqa: E402
from src.modeling import TrainImputerScaler  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
DEV = [
    "run-20261107T075840Z-834d92569d0d",
    "run-20261107T130212Z-a8d08382d9e7",
]
INNER = "run-20261107T141531Z-26c396f21530"
CAP = 0.016


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def train_net(kind: str, x_train, y_train, x_all, seed: int = 20261111):
    import torch

    torch.manual_seed(seed)
    classes = ["NORMAL", "ESR", "LEAK", "HEAT"]
    index = {name: i for i, name in enumerate(classes)}
    y_index = torch.tensor([index[value] for value in y_train], dtype=torch.long)
    weight = torch.tensor(sample_weights(y_train, "sqrt"), dtype=torch.float32)
    counts = np.bincount(y_index.numpy(), minlength=4).astype(np.float64)
    class_weight = torch.tensor(np.sqrt(len(y_train) / np.maximum(counts, 1.0)), dtype=torch.float32)
    class_weight = class_weight / class_weight.mean()
    n_in = x_train.shape[1]
    if kind == "deep_mlp":
        net = torch.nn.Sequential(
            torch.nn.Linear(n_in, 64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4),
        )
    elif kind == "layernorm_mlp":
        net = torch.nn.Sequential(
            torch.nn.Linear(n_in, 64), torch.nn.LayerNorm(64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32), torch.nn.LayerNorm(32), torch.nn.ReLU(), torch.nn.Linear(32, 4),
        )
    elif kind == "feature_attention":
        net = FeatureAttention(n_in)
    else:
        net = ResidualFault(n_in)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weight, reduction="none")
    xt = torch.tensor(x_train, dtype=torch.float32)
    n = len(xt)
    rng = np.random.default_rng(seed)
    best, best_state, wait = 1e9, None, 0
    cut = max(1, int(n * 0.85))
    for _ in range(25):
        net.train()
        order = rng.permutation(cut)
        total = 0.0
        for start in range(0, cut, 256):
            batch = order[start:start + 256]
            xb = xt[batch]
            yb = y_index[batch]
            wb = weight[batch]
            opt.zero_grad()
            loss = (loss_fn(net(xb), yb) * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
        net.eval()
        with torch.no_grad():
            tail = loss_fn(net(xt[cut:]), y_index[cut:]).mean().item()
        if tail < best:
            best, wait = tail, 0
            best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 5:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred_i = torch.argmax(net(torch.tensor(x_all, dtype=torch.float32)), dim=1).numpy()
    return net, np.asarray(classes)[pred_i], best


class ResidualFault(torch.nn.Module if False else object):
    pass


def _modules():
    import torch

    class Residual(torch.nn.Module):
        def __init__(self, n_in):
            super().__init__()
            self.inp = torch.nn.Linear(n_in, 64)
            self.fc1 = torch.nn.Linear(64, 64)
            self.fc2 = torch.nn.Linear(64, 64)
            self.out = torch.nn.Linear(64, 4)

        def forward(self, x):
            h = torch.relu(self.inp(x))
            return self.out(h + torch.relu(self.fc2(torch.relu(self.fc1(h)))))

    class Attention(torch.nn.Module):
        def __init__(self, n_in):
            super().__init__()
            self.score = torch.nn.Linear(n_in, n_in)
            self.out = torch.nn.Sequential(torch.nn.Linear(n_in, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))

        def forward(self, x):
            weights = torch.softmax(self.score(x), dim=1)
            return self.out(x * weights)

    return Residual, Attention


def main():
    import torch
    global ResidualFault, FeatureAttention
    ResidualFault, FeatureAttention = _modules()
    cache = OPT / "results" / "cache" / "windows_30_72321.pkl"
    windows = pd.read_pickle(cache)
    names = window_feature_names()
    frame = load_frame(REAL / "data" / "processed" / "cgt_eligible.csv")
    events = _event_table(frame)
    dev = windows["run_id"].isin(DEV).to_numpy()
    scaler = TrainImputerScaler().fit(windows.loc[dev, names].to_numpy(float))
    x = scaler.transform(windows[names].to_numpy(float))
    y = windows["label"].to_numpy()
    order = np.argsort(windows.loc[dev, "t_end"].to_numpy(), kind="mergesort")
    dev_index = np.flatnonzero(dev)[order]
    baseline = next(row for row in json.loads((OPT / "results" / "experiment_a" / "development.json").read_text(encoding="utf-8")) if row["name"] == "hgb_logistic_average")
    rows = []
    grace = 20.0
    for kind in ("deep_mlp", "residual_mlp", "layernorm_mlp", "feature_attention"):
        print("train", kind, flush=True)
        _net, pred, tail = train_net("residual_mlp" if kind == "residual_mlp" else kind, x[dev_index], y[dev_index], x)
        inner = score_runs(windows, pred, events, [INNER], grace)
        official = pack_metrics(windows, pred, events, "val", grace)
        row = public_row(kind, "base44_30s", inner)
        row["normal_predicted_fault_rate"] = official["window"]["normal_predicted_fault_rate"]
        row["official_val_macro_f1"] = official["window"]["macro_f1"]
        row["train_tail_loss"] = tail
        rows.append(row)
        write_json(HERE / "results" / "fault" / "development.json", rows)
        print(kind, row["macro_f1"], row["LEAK_onset_recall"], row["normal_predicted_fault_rate"], flush=True)
        del _net
    eligible = [row for row in rows if row["normal_predicted_fault_rate"] is not None and row["normal_predicted_fault_rate"] <= CAP]
    pool = eligible or rows
    chosen = max(pool, key=lambda row: (row["LEAK_onset_recall"] or -1, row["macro_f1"] or -1, -(row["LEAK_mean_delay_s"] or 1e9)))
    beats = (
        (chosen["LEAK_onset_recall"] or -1) >= (baseline["LEAK_onset_recall"] or -1)
        and (chosen["macro_f1"] or -1) > baseline["macro_f1"]
        and (chosen["normal_predicted_fault_rate"] or 1) <= CAP
        and (chosen["ESR_onset_recall"] or 0) >= (baseline["ESR_onset_recall"] or 0) - 0.05
        and (chosen["HEAT_onset_recall"] or 0) >= (baseline["HEAT_onset_recall"] or 0) - 0.05
    )
    selection = {
        "baseline": "hgb_logistic_average",
        "baseline_inner_macro_f1": baseline["macro_f1"],
        "baseline_inner_leak_onset": baseline["LEAK_onset_recall"],
        "baseline_official_val_false_alarm": baseline["normal_predicted_fault_rate"],
        "chosen": chosen["name"],
        "beats_saved_baseline_on_inner_holdout": bool(beats),
        "test_scored": False,
        "reason": "A new network is not adopted unless the inner holdout is better on LEAK and macro F1 without raising ESR or HEAT onset by more than 0.05 or breaking the 0.016 false-alarm cap.",
        "original_mlops_mlp_weights": "NOT_FOUND",
        "mlops_architecture_from_source": "17 features per cell, Linear 17 to 32 ReLU, Linear 32 to 4, CrossEntropy. Not the same input as these 44 pack-window features.",
    }
    write_json(HERE / "results" / "fault" / "selection.json", selection)
    print(json.dumps(selection), flush=True)


if __name__ == "__main__":
    main()
