"""Residual regressors with the published temperature-rise detector restored.

Thresholds come from validation normal scores. Test numbers are stored and are not used for selection.
Official validation has no LEAK events.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety import check_disk, update_status, write_json  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REAL = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REAL))
sys.path.insert(0, str(REAL / "model_optimization" / "src"))

from common.data import load_frame  # noqa: E402
from src.modeling import (  # noqa: E402
    TrainImputerScaler,
    _apply_thresholds,
    _detector_view,
    _event_table,
    _normal_mask,
    _predict_persistence,
    _split_detector_metrics,
    _xy,
    build_pairs,
    regression_scores,
    temperature_channels,
)


def cfg():
    return yaml.safe_load((HERE / "configs" / "experiment.yaml").read_text(encoding="utf-8"))


def fit_multi(kind, x, y, seed=20261111):
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=0.1)
    elif kind == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=60, max_depth=12, min_samples_leaf=5, random_state=seed, n_jobs=1)
    elif kind == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        model = ExtraTreesRegressor(n_estimators=60, max_depth=12, min_samples_leaf=5, random_state=seed, n_jobs=1)
    elif kind == "xgboost":
        from sklearn.multioutput import MultiOutputRegressor
        from xgboost import XGBRegressor
        model = MultiOutputRegressor(XGBRegressor(n_estimators=80, max_depth=6, learning_rate=0.08, random_state=seed, n_jobs=1, verbosity=0))
    elif kind == "lightgbm":
        from lightgbm import LGBMRegressor
        from sklearn.multioutput import MultiOutputRegressor
        model = MultiOutputRegressor(LGBMRegressor(n_estimators=80, max_depth=6, learning_rate=0.08, random_state=seed, n_jobs=1, verbose=-1))
    elif kind == "catboost":
        from catboost import CatBoostRegressor
        from sklearn.multioutput import MultiOutputRegressor
        model = MultiOutputRegressor(CatBoostRegressor(iterations=80, depth=6, learning_rate=0.08, random_seed=seed, verbose=False, allow_writing_files=False))
    else:
        raise ValueError(kind)
    model.fit(x, y)
    return model


def torch_predict(x_train, y_train, x_all, broken):
    import torch

    torch.manual_seed(20261111)
    if broken:
        net = torch.nn.Sequential(torch.nn.Linear(x_train.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
        xt = torch.tensor(x_train, dtype=torch.float32)
        yt = torch.tensor(y_train, dtype=torch.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        loss_fn = torch.nn.MSELoss()
        for _ in range(20):
            opt.zero_grad()
            loss_fn(net(xt), yt).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            return net(torch.tensor(x_all, dtype=torch.float32)).numpy(), {"recipe": "v1_full_batch_20_epochs_unscaled_target"}
    y_mean, y_std = y_train.mean(0), y_train.std(0)
    y_std = np.where(y_std < 1e-8, 1.0, y_std)
    xt = torch.tensor(x_train, dtype=torch.float32)
    yt = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(x_train.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    rng = np.random.default_rng(20261111)
    cut = max(1, int(len(xt) * 0.85))
    best, state = 1e9, None
    for _ in range(25):
        net.train()
        order = rng.permutation(cut)
        for start in range(0, cut, 256):
            batch = order[start:start + 256]
            opt.zero_grad()
            loss_fn(net(xt[batch]), yt[batch]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(loss_fn(net(xt[cut:]), yt[cut:]))
        if val < best:
            best = val
            state = {key: value.detach().clone() for key, value in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        scaled = net(torch.tensor(x_all, dtype=torch.float32)).numpy()
    return scaled * y_std + y_mean, {"recipe": "standardized_target_minibatch_early_stop", "inverse": "prediction * train_std + train_mean"}


def sequence_predict(x, y, train, groups, kind):
    import torch

    torch.manual_seed(20261111)
    length = 8
    seq = np.zeros((len(x), length, x.shape[1]), dtype=np.float32)
    order = np.arange(len(x))
    # pairs are already time-ordered within each run by build_pairs.
    start = 0
    while start < len(groups):
        stop = start
        while stop < len(groups) and groups[stop] == groups[start]:
            stop += 1
        for pos in range(start, stop):
            left = max(start, pos - length + 1)
            seq[pos, -(pos - left + 1):] = x[left:pos + 1]
        start = stop
    y_mean, y_std = y[train].mean(0), y[train].std(0)
    y_std = np.where(y_std < 1e-8, 1.0, y_std)
    net_kind = kind
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if net_kind == "gru":
                self.core = torch.nn.GRU(x.shape[1], 32, batch_first=True)
            else:
                self.c1 = torch.nn.Conv1d(x.shape[1], 32, 3, padding=1)
                self.c2 = torch.nn.Conv1d(32, 32, 3, padding=2, dilation=2)
            self.out = torch.nn.Linear(32, 4)

        def forward(self, value):
            if net_kind == "gru":
                h = self.core(value)[0][:, -1, :]
            else:
                h = torch.relu(self.c2(torch.relu(self.c1(value.transpose(1, 2))))).mean(2)
            return self.out(h)

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    idx = np.flatnonzero(train)
    xt = torch.tensor(seq[idx])
    yt = torch.tensor((y[idx] - y_mean) / y_std, dtype=torch.float32)
    for _ in range(12):
        net.train()
        perm = np.random.default_rng(20261111).permutation(len(idx))
        for start_b in range(0, len(perm), 256):
            batch = perm[start_b:start_b + 256]
            opt.zero_grad()
            loss_fn(net(xt[batch]), yt[batch]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(seq)).numpy()
    return pred * y_std + y_mean


def detect(pairs, pred, temp, events, volt_threshold=None):
    bundle = _detector_view(pairs, pred, temp, 0.2, 2.5, "rise")
    view = bundle["view"]
    normal = ((view["split"] == "val") & (view["label"] == "NORMAL") & (view["source_label"] == "NORMAL")).to_numpy()
    if volt_threshold is None:
        volt_threshold = float(np.quantile(bundle["volt_score"][normal], 0.999))
    alarm, cell = _apply_thresholds(bundle, float(volt_threshold), 0.7)
    out = {"volt_threshold_v": float(volt_threshold), "temp_threshold_c": 0.7, "alpha": 0.2, "temp_mode": "rise"}
    for split in ("val", "test"):
        metrics = _split_detector_metrics(bundle, alarm, cell, events, split, 20.0)
        metrics.pop("events", None)
        out[split] = metrics
    return out


def phase_mae(pairs, y, pred, split="val"):
    mask = _normal_mask(pairs, split)
    err = np.abs(y[mask] - pred[mask]).mean(axis=1)
    phases = pairs.loc[mask, "phase"].astype(str).to_numpy()
    return {phase: float(err[phases == phase].mean()) for phase in sorted(set(phases)) if (phases == phase).any()}


def main():
    check_disk()
    config = cfg()
    frame = load_frame(REAL / "data" / "processed" / "cgt_eligible.csv")
    pairs = build_pairs(frame, 0.5, 2.0).reset_index(drop=True)
    events = _event_table(frame)
    temp = temperature_channels(frame, 300.0, 2.5)
    x, y = _xy(pairs)
    train = _normal_mask(pairs, "train")
    scaler = TrainImputerScaler().fit(x[train])
    xs = scaler.transform(x)
    print("pairs", len(pairs), "train normal", int(train.sum()), flush=True)
    rows = []
    predictions = {"persistence": _predict_persistence(pairs)}
    for kind in ("ridge", "random_forest", "extra_trees", "xgboost", "lightgbm", "catboost"):
        print("fit", kind, flush=True)
        try:
            model = fit_multi(kind, xs[train], y[train])
            predictions[kind] = model.predict(xs)
            del model
        except Exception as exc:
            rows.append({"model": kind, "status": "FAILED", "error": str(exc)})
            update_status(f"residual_{kind}", "FAILED", error=str(exc))
        gc.collect()
    predictions["torch_v1_recipe"], note_broken = torch_predict(xs[train], y[train], xs, True)
    predictions["torch_scaled"], note_fixed = torch_predict(xs[train], y[train], xs, False)
    predictions["gru"] = sequence_predict(xs, y, train, pairs["run_id"].to_numpy(), "gru")
    predictions["tcn"] = sequence_predict(xs, y, train, pairs["run_id"].to_numpy(), "tcn")
    published = config["published_detector"]
    for name, pred in predictions.items():
        val = regression_scores(y[_normal_mask(pairs, "val")], pred[_normal_mask(pairs, "val")])
        detector = detect(pairs, pred, temp, events)
        row = {
            "model": name, "status": "COMPLETED", "val_mae_v": val["mae_v"], "val_rmse_v": val["rmse_v"],
            "val_mae_by_cell_v": [float(np.abs(y[_normal_mask(pairs, "val"), col] - pred[_normal_mask(pairs, "val"), col]).mean()) for col in range(4)],
            "val_phase_mae_v": phase_mae(pairs, y, pred),
            "detector": detector,
        }
        if name == "torch_v1_recipe":
            row["diagnosis"] = note_broken
        if name == "torch_scaled":
            row["diagnosis"] = note_fixed
        rows.append(row)
        write_json(HERE / "results" / "residual" / "models.json", rows)
        print(name, row["val_mae_v"], detector["val"].get("HEAT_onset_recall"), flush=True)
        update_status(f"residual_{name}", "COMPLETED", val_mae=row["val_mae_v"])
        gc.collect()
    frozen = detect(pairs, predictions["persistence"], temp, events, volt_threshold=published["volt_threshold_v"])
    write_json(HERE / "results" / "residual" / "published_threshold_check.json", frozen)
    def ok(row):
        if row.get("status") != "COMPLETED":
            return False
        val = row["detector"]["val"]
        return (
            row["val_mae_v"] <= config["v1_residual_val_mae_v"]
            and (val.get("HEAT_onset_recall") or 0) >= published["val_heat_onset_recall"]
            and (val.get("ESR_onset_recall") or 0) >= published["val_esr_onset_recall"]
            and (val.get("normal_alarm_onsets") or 99) <= published["val_normal_onsets"]
        )
    challengers = [row for row in rows if ok(row) and row["model"] != "ridge"]
    adopted = min(challengers, key=lambda row: row["val_mae_v"])["model"] if challengers else "ridge"
    write_json(HERE / "results" / "residual" / "selection.json", {
        "adopted": adopted,
        "beats_published_ridge_and_detector": bool(challengers),
        "test_used_for_selection": False,
        "val_leak_events": "Official validation has no LEAK events, so LEAK recall cannot be optimized on that split.",
        "rule": config["residual_adopt_rule"],
        "published_detector_kept": "persistence plus temperature rise, alpha 0.2, temp threshold 0.7 C",
    })
    update_status("residual_selection", "COMPLETED", adopted=adopted)
    print("adopted", adopted, flush=True)


if __name__ == "__main__":
    main()
