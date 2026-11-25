"""Compare voltage regressors. Thresholds come from validation normal scores only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
REAL = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REAL))
sys.path.insert(0, str(REAL / "model_optimization" / "src"))

from common.data import load_frame  # noqa: E402
from src.modeling import (  # noqa: E402
    TrainImputerScaler,
    _event_table,
    _normal_mask,
    _predict_persistence,
    _xy,
    build_pairs,
    regression_scores,
)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def ewma_score(pairs: pd.DataFrame, residual: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    score = residual.max(axis=1)
    out = np.zeros(len(score), dtype=np.float64)
    for run_id, index in pairs.groupby("run_id", sort=False).groups.items():
        idx = np.asarray(list(index))
        order = np.argsort(pairs.loc[idx, "t"].to_numpy(), kind="mergesort")
        idx = idx[order]
        state = 0.0
        seen = False
        for pos in idx:
            value = float(score[pos])
            state = value if not seen else alpha * value + (1.0 - alpha) * state
            seen = True
            out[pos] = state
    return out


def event_recall(pairs, alarm, events, split, label, grace=20.0):
    part = pairs[pairs["split"] == split]
    hits = total = 0
    for event in events[(events["split"] == split) & (events["label"] == label)].itertuples(index=False):
        total += 1
        run = part[part["run_id"] == event.run_id]
        before = run[run["t"] < event.t_start]
        already = bool(len(before) and bool(alarm[before.index[-1]]))
        inside = run[(run["t"] >= event.t_start) & (run["t"] <= event.t_end + grace)]
        if len(inside) and bool(alarm[inside.index].any()) and not already:
            hits += 1
    return {"events": total, "onset": hits, "recall": (hits / total) if total else None}


def fit_predict(name, x_train, y_train, x_all):
    if name == "ridge":
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=0.1)
        model.fit(x_train, y_train)
        return model.predict(x_all)
    if name == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor
        model = MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=60, max_depth=6, learning_rate=0.1, random_state=20261111))
        model.fit(x_train, y_train)
        return model.predict(x_all)
    import torch
    torch.manual_seed(20261111)
    xt = torch.tensor(x_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    for _ in range(20):
        opt.zero_grad()
        loss_fn(net(xt), yt).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(x_all, dtype=torch.float32)).numpy()


def main():
    frame = load_frame(REAL / "data" / "processed" / "cgt_eligible.csv")
    print("building pairs", flush=True)
    pairs = build_pairs(frame, 0.5, 2.0).reset_index(drop=True)
    events = _event_table(frame)
    x, y = _xy(pairs)
    train = _normal_mask(pairs, "train")
    scaler = TrainImputerScaler().fit(x[train])
    xs = scaler.transform(x)
    rows = []
    predictions = {"persistence": _predict_persistence(pairs)}
    for name in ("ridge", "hist_gradient_boosting", "torch_mlp"):
        print("fit", name, flush=True)
        predictions[name] = fit_predict(name, xs[train], y[train], xs)
    for name, pred in predictions.items():
        residual = np.abs(y - pred)
        val = regression_scores(y[_normal_mask(pairs, "val")], pred[_normal_mask(pairs, "val")])
        score = ewma_score(pairs, residual)
        val_normal = score[_normal_mask(pairs, "val")]
        threshold = float(np.quantile(val_normal, 0.999))
        alarm = score >= threshold
        row = {"model": name, "val_mae_v": val["mae_v"], "val_rmse_v": val["rmse_v"], "threshold_from_val_q999": threshold}
        for split in ("val", "test"):
            normal = _normal_mask(pairs, split)
            row[f"{split}_normal_alarm_rate"] = float(alarm[normal].mean()) if normal.any() else None
            for label in ("ESR", "LEAK", "HEAT"):
                row[f"{split}_{label}"] = event_recall(pairs, alarm, events, split, label)
        rows.append(row)
        write_json(HERE / "results" / "residual" / "models.json", rows)
        print(name, row["val_mae_v"], row["val_LEAK"], row["val_HEAT"], flush=True)
    best_mae = min(rows, key=lambda row: row["val_mae_v"])
    write_json(HERE / "results" / "residual" / "summary.json", {
        "lowest_val_mae": best_mae["model"],
        "published_detector": "persistence residual plus temperature rise, not refit here",
        "this_detector": "EWMA alpha 0.2 of the max absolute cell residual. Threshold is the 0.999 quantile of validation normal scores.",
        "test_used_for_selection": False,
        "rows": rows,
    })
    print("done", flush=True)


if __name__ == "__main__":
    main()
