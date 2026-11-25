"""V2 Ren RUL search. Reads cycles.csv once, then uses the compact landmark table.

The outer cell folds and the leave-one-batch folds are not used to choose
hyperparameters, features, the torch loss, or the interval method.
"""
from __future__ import annotations

import gc as garbage
import importlib.util
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety import check_disk, update_status, write_json  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(r"D:\Github repos\mlops_backend")
sys.path.insert(0, str(ROOT))

FEATURE_NAMES = [
    "soh", "soh_slope", "esr_ratio", "esr_slope", "cycle_k",
    "soh_slope_50", "soh_slope_100", "soh_slope_500", "soh_curvature",
    "esr_slope_50", "cap_drop", "soh_std", "log10_cycle", "slope_gap_50_500",
]
FEATURE_SETS = {
    "base": [0, 1, 2, 3, 4],
    "base_plus_slopes": [0, 1, 2, 3, 4, 5, 6, 7, 13],
    "base_plus_all": list(range(14)),
}
# Twelve configs, including the V1 Extra Trees settings. Fixed before any V2 score.
ET_GRID = [
    {"name": "v1", "n_estimators": 80, "max_depth": 12, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": 1.0, "bootstrap": False, "criterion": "squared_error", "censored_weight": 1.0},
    {"name": "more_trees", "n_estimators": 200, "max_depth": 12, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": 1.0, "bootstrap": False, "criterion": "squared_error", "censored_weight": 1.0},
    {"name": "deeper", "n_estimators": 120, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0, "bootstrap": False, "criterion": "squared_error", "censored_weight": 1.0},
    {"name": "sqrt_features", "n_estimators": 160, "max_depth": 16, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": "sqrt", "bootstrap": False, "criterion": "squared_error", "censored_weight": 1.0},
    {"name": "leaf4", "n_estimators": 160, "max_depth": 16, "min_samples_split": 4, "min_samples_leaf": 4, "max_features": 0.8, "bootstrap": False, "criterion": "squared_error", "censored_weight": 1.0},
    {"name": "bootstrap", "n_estimators": 160, "max_depth": 14, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": 0.8, "bootstrap": True, "criterion": "squared_error", "censored_weight": 1.0},
    {"name": "downweight_censored", "n_estimators": 160, "max_depth": 16, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": 1.0, "bootstrap": False, "criterion": "squared_error", "censored_weight": 0.25},
    {"name": "half_censored", "n_estimators": 120, "max_depth": 12, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": "sqrt", "bootstrap": False, "criterion": "squared_error", "censored_weight": 0.5},
    {"name": "split8", "n_estimators": 120, "max_depth": 18, "min_samples_split": 8, "min_samples_leaf": 4, "max_features": "sqrt", "bootstrap": False, "criterion": "squared_error", "censored_weight": 0.25},
    {"name": "shallow_wide", "n_estimators": 300, "max_depth": 8, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 1.0, "bootstrap": False, "criterion": "squared_error", "censored_weight": 1.0},
    {"name": "absolute_small", "n_estimators": 40, "max_depth": 12, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": 1.0, "bootstrap": False, "criterion": "absolute_error", "censored_weight": 1.0},
    {"name": "regularized", "n_estimators": 200, "max_depth": 10, "min_samples_split": 6, "min_samples_leaf": 3, "max_features": 0.6, "bootstrap": True, "criterion": "squared_error", "censored_weight": 0.25},
]


def load_rul():
    spec = importlib.util.spec_from_file_location("mlops_rul", ROOT / "app" / "pipelines" / "rul.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config():
    return yaml.safe_load((HERE / "configs" / "experiment.yaml").read_text(encoding="utf-8"))


def _slope(cycle, values, window):
    recent = cycle >= cycle[-1] - window
    if int(recent.sum()) < 3:
        return 0.0
    t = cycle[recent] / 1000.0
    if float(np.ptp(t)) <= 0:
        return 0.0
    try:
        return float(np.polyfit(t, values[recent], 1)[0])
    except Exception:
        return 0.0


def row_features(rul, cycle, cap, esr, c0, r0):
    base = rul.features(cycle, cap, esr, c0, r0, True)
    soh = cap / c0
    ratio = esr / r0
    s50 = _slope(cycle, soh, 50)
    s100 = _slope(cycle, soh, 100)
    s500 = _slope(cycle, soh, 500)
    recent = cycle >= cycle[-1] - rul.WINDOW
    t = cycle[recent] / 1000.0
    curv = 0.0
    if int(recent.sum()) >= 4 and float(np.ptp(t)) > 0:
        try:
            curv = float(np.polyfit(t, soh[recent], 2)[0])
        except Exception:
            curv = 0.0
    extra = np.array([
        s50, s100, s500, curv, _slope(cycle, ratio, 50),
        1.0 - float(base[0]), float(np.std(soh[recent])) if int(recent.sum()) else 0.0,
        float(np.log10(max(float(cycle[-1]), 1.0))), s50 - s500,
    ], dtype=np.float64)
    return np.concatenate([base, extra])


def build_samples(rul, csv_path: Path):
    cache = HERE / "results" / "rul" / "samples.npz"
    meta_path = HERE / "results" / "rul" / "cells.json"
    if cache.exists() and meta_path.exists():
        print("reuse landmark cache", cache, flush=True)
        return np.load(cache, allow_pickle=False), json_load(meta_path)
    tracemalloc.start()
    cells = rul.load_ren(str(csv_path))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    obs, cen, early = [], [], []
    meta = {}
    for cid, cell in cells.items():
        eol = rul.eol_cycle(cell, rul.EOL_SOH)
        last = float(cell["cycle"][-1])
        meta[cid] = {"last": last, "eol": None if eol is None else float(eol), "batch": cid.split("_")[0]}
        c0, r0 = rul._baseline(cell["cap"]), rul._baseline(cell["esr"])
        if eol is None:
            pseudo = float(rul.pseudo_eol(cell, rul.EOL_SOH))
            meta[cid]["pseudo"] = pseudo
            for t in np.arange(rul.WINDOW, last, rul.STRIDE):
                seen = cell["cycle"] <= t
                if int(seen.sum()) < rul.MIN_POINTS:
                    continue
                feat = row_features(rul, cell["cycle"][seen], cell["cap"][seen], cell["esr"][seen], c0, r0)
                cen.append((feat, pseudo - float(t), cid, float(t)))
            for t in np.arange(rul.WINDOW, last - rul.STRIDE, 2 * rul.STRIDE):
                seen = cell["cycle"] <= t
                if int(seen.sum()) < rul.MIN_POINTS:
                    continue
                feat = row_features(rul, cell["cycle"][seen], cell["cap"][seen], cell["esr"][seen], c0, r0)
                early.append((feat, cid, float(t)))
        else:
            for t in np.arange(rul.WINDOW, eol, rul.STRIDE):
                seen = cell["cycle"] <= t
                if int(seen.sum()) < rul.MIN_POINTS:
                    continue
                feat = row_features(rul, cell["cycle"][seen], cell["cap"][seen], cell["esr"][seen], c0, r0)
                obs.append((feat, float(eol) - float(t), cid, float(t)))
    def pack(rows, with_y):
        x = np.vstack([row[0] for row in rows]).astype(np.float64)
        groups = np.asarray([row[2 if with_y else 1] for row in rows])
        times = np.asarray([row[3 if with_y else 2] for row in rows], dtype=np.float64)
        if with_y:
            y = np.asarray([row[1] for row in rows], dtype=np.float64)
            return x, y, groups, times
        return x, groups, times
    x_obs, y_obs, g_obs, t_obs = pack(obs, True)
    x_cen, y_cen, g_cen, t_cen = pack(cen, True)
    x_early, g_early, t_early = pack(early, False)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x_obs=x_obs, y_obs=y_obs, g_obs=g_obs, t_obs=t_obs, x_cen=x_cen, y_cen=y_cen, g_cen=g_cen, t_cen=t_cen, x_early=x_early, g_early=g_early, t_early=t_early)
    write_json(meta_path, meta)
    write_json(HERE / "results" / "rul" / "audit.json", {
        "cycles_csv": str(csv_path), "raw_rar_opened": False, "n_cells": len(meta),
        "cells_reached_eol": sum(row["eol"] is not None for row in meta.values()),
        "cells_censored": sum(row["eol"] is None for row in meta.values()),
        "observed_rows": int(len(y_obs)), "censored_train_rows": int(len(y_cen)),
        "early_audit_rows": int(len(t_early)), "load_tracemalloc_peak_bytes": int(peak),
        "features": FEATURE_NAMES,
    })
    del cells
    garbage.collect()
    return np.load(cache, allow_pickle=False), meta


def json_load(path: Path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def folds_of(cell_ids, seed, n_folds):
    rng = np.random.default_rng(seed)
    order = sorted(cell_ids)
    rng.shuffle(order)
    return {cid: index % n_folds for index, cid in enumerate(order)}


def _mask(groups, held):
    held = list(held)
    return np.isin(groups, held)


def fit_et(params, x, y, w, seed):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    model = ExtraTreesRegressor(
        n_estimators=int(params["n_estimators"]), max_depth=params["max_depth"],
        min_samples_split=int(params["min_samples_split"]), min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=params["max_features"], bootstrap=bool(params["bootstrap"]),
        criterion=params["criterion"], random_state=seed, n_jobs=1,
    )
    model.fit(scaler.transform(x), y, sample_weight=w)
    return {"scaler": scaler, "model": model}


def predict_et(fitted, x):
    return np.maximum(fitted["model"].predict(fitted["scaler"].transform(x)), 0.0)


def stack_train(data, columns, train_cells, censored_weight):
    obs = ~_mask(data["g_obs"], train_cells) if False else _mask(data["g_obs"], train_cells)
    # The caller passes the cells to KEEP.
    keep = _mask(data["g_obs"], train_cells)
    keep_c = _mask(data["g_cen"], train_cells)
    x = np.vstack([data["x_obs"][keep][:, columns], data["x_cen"][keep_c][:, columns]])
    y = np.concatenate([data["y_obs"][keep], data["y_cen"][keep_c]])
    w = np.concatenate([np.ones(int(keep.sum())), np.full(int(keep_c.sum()), censored_weight)])
    return x, y, w


def point_mae(data, columns, fold_of, n_folds, params):
    errors = []
    ys = []
    for fold in range(n_folds):
        test_cells = {cid for cid, value in fold_of.items() if value == fold}
        train_cells = [cid for cid in fold_of if cid not in test_cells]
        te = _mask(data["g_obs"], test_cells)
        if int(te.sum()) == 0:
            continue
        x, y, w = stack_train(data, columns, train_cells, params["censored_weight"])
        pred = predict_et(fit_et(params, x, y, w, 0), data["x_obs"][te][:, columns])
        errors.append(np.abs(pred - data["y_obs"][te]))
        ys.append(data["y_obs"][te])
    err = np.concatenate(errors)
    truth = np.concatenate(ys)
    return float(err.mean()), bin_mae(err, truth)


def bin_mae(err, truth):
    out = {}
    for name, mask in (("0-1000", truth < 1000), ("1000-3000", (truth >= 1000) & (truth < 3000)), ("3000+", truth >= 3000)):
        out[name] = float(err[mask].mean()) if mask.any() else None
    return out


def early_rate(fitted, data, columns):
    if len(data["t_early"]) == 0:
        return None
    pred = predict_et(fitted, data["x_early"][:, columns])
    last = data["last_of"]
    early = 0
    for index, group in enumerate(data["g_early"]):
        if float(data["t_early"][index] + pred[index]) < last[str(group)]:
            early += 1
    return early / len(pred)


def prepare(data_npz, meta):
    return {
        "x_obs": data_npz["x_obs"], "y_obs": data_npz["y_obs"], "g_obs": data_npz["g_obs"].astype(str), "t_obs": data_npz["t_obs"],
        "x_cen": data_npz["x_cen"], "y_cen": data_npz["y_cen"], "g_cen": data_npz["g_cen"].astype(str), "t_cen": data_npz["t_cen"],
        "x_early": data_npz["x_early"], "g_early": data_npz["g_early"].astype(str), "t_early": data_npz["t_early"],
        "last_of": {cid: float(row["last"]) for cid, row in meta.items()},
        "eol_of": {cid: row["eol"] for cid, row in meta.items()},
        "cells": list(meta),
    }


def fit_tree(kind, params, x, y, w, seed):
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    common = dict(n_estimators=params["n_estimators"], max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"], random_state=seed, n_jobs=1)
    if kind == "extra_trees":
        model = ExtraTreesRegressor(max_features=params.get("max_features", 1.0), bootstrap=params.get("bootstrap", False), criterion=params.get("criterion", "squared_error"), min_samples_split=params.get("min_samples_split", 2), **common)
    elif kind == "random_forest":
        model = RandomForestRegressor(max_features=params.get("max_features", 1.0), min_samples_split=params.get("min_samples_split", 2), **common)
    else:
        raise ValueError(kind)
    model.fit(scaler.transform(x), y, sample_weight=w)
    return {"kind": kind, "scaler": scaler, "model": model}


def fit_boost(kind, x, y, seed):
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=10, random_state=seed, n_jobs=1, verbose=-1)
    elif kind == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8, random_state=seed, n_jobs=1, verbosity=0)
    elif kind == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(iterations=200, depth=6, learning_rate=0.05, random_seed=seed, verbose=False, allow_writing_files=False)
    else:
        raise ValueError(kind)
    model.fit(xs, y)
    return {"kind": kind, "scaler": scaler, "model": model}


def predict_generic(fitted, x):
    return np.maximum(fitted["model"].predict(fitted["scaler"].transform(x)), 0.0)


def sequences_from(x, groups, times, length=8):
    seq = np.zeros((len(x), length, x.shape[1]), dtype=np.float32)
    order = np.lexsort((times, groups))
    current, bucket = None, []
    buckets = []
    for index in order:
        group = groups[index]
        if group != current:
            if bucket:
                buckets.append(bucket)
            current, bucket = group, []
        bucket.append(index)
    if bucket:
        buckets.append(bucket)
    for bucket in buckets:
        for pos, index in enumerate(bucket):
            take = bucket[max(0, pos - length + 1):pos + 1]
            seq[index, -len(take):] = x[take]
    return seq


def fit_torch_point(kind, x, y, groups, times, seed, loss_name, epochs, patience, censored_weight, censored_mask):
    import torch
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cells = np.array(sorted(set(groups.tolist())))
    rng.shuffle(cells)
    hold = set(cells[:max(1, int(len(cells) * 0.15))].tolist())
    fit_m = np.array([group not in hold for group in groups])
    val_m = ~fit_m
    if int(val_m.sum()) == 0:
        fit_m[:] = True
        val_m = fit_m
    scaler = StandardScaler().fit(x[fit_m])
    xs = scaler.transform(x).astype(np.float32)
    y = y.astype(np.float64)
    if loss_name == "log1p_mse":
        y_fit = np.log1p(y)
        y_mean, y_std = 0.0, 1.0
    else:
        y_mean, y_std = float(y[fit_m].mean()), float(y[fit_m].std() or 1.0)
        y_fit = (y - y_mean) / y_std
    weights = np.ones(len(y), dtype=np.float32)
    weights[censored_mask] = censored_weight
    counts = {group: max(1, int((groups[fit_m] == group).sum())) for group in set(groups[fit_m].tolist())}
    for index, group in enumerate(groups):
        if group in counts:
            weights[index] /= counts[group]
    weights[fit_m] *= len(weights[fit_m]) / weights[fit_m].sum()
    seq = sequences_from(xs, groups, times) if kind in {"gru", "lstm", "tcn"} else None
    width = 32 if kind in {"gru", "lstm", "tcn"} else 64
    net = make_net(kind, xs.shape[1], width)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.SmoothL1Loss(reduction="none") if loss_name == "huber" else torch.nn.MSELoss(reduction="none")
    xt = torch.tensor(xs)
    yt = torch.tensor(y_fit, dtype=torch.float32)
    wt = torch.tensor(weights)
    st = torch.tensor(seq) if seq is not None else None
    best, best_state, wait, curve = 1e18, None, 0, []
    fit_idx = np.flatnonzero(fit_m)
    for epoch in range(epochs):
        net.train()
        rng.shuffle(fit_idx)
        for start in range(0, len(fit_idx), 128):
            batch = fit_idx[start:start + 128]
            opt.zero_grad()
            pred = forward_net(net, xt[batch] if st is None else st[batch])
            loss = (loss_fn(pred, yt[batch]) * wt[batch]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            val_src = xt[val_m] if st is None else st[val_m]
            raw = forward_net(net, val_src).numpy()
        pred_y = np.expm1(raw) if loss_name == "log1p_mse" else raw * y_std + y_mean
        score = float(np.mean(np.abs(np.maximum(pred_y, 0.0) - y[val_m])))
        curve.append({"epoch": epoch, "val_mae": score})
        if score < best:
            best, wait = score, 0
            best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    check = float(np.max(np.abs(np.expm1(np.log1p(y[:32])) - y[:32])))
    return {"kind": kind, "net": net, "scaler": scaler, "y_mean": y_mean, "y_std": y_std, "loss": loss_name, "curve": curve, "inverse_max_abs_error": check}


def make_net(kind, n_in, width):
    import torch

    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = torch.nn.Linear(n_in, width)
            self.fc1 = torch.nn.Linear(width, width)
            self.fc2 = torch.nn.Linear(width, width)
            self.out = torch.nn.Linear(width, 1)

        def forward(self, x):
            h = torch.relu(self.inp(x))
            return self.out(h + torch.relu(self.fc2(torch.relu(self.fc1(h))))).squeeze(1)

    class Seq(torch.nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode
            if mode == "gru":
                self.rnn = torch.nn.GRU(n_in, width, batch_first=True)
            elif mode == "lstm":
                self.rnn = torch.nn.LSTM(n_in, width, batch_first=True)
            else:
                self.c1 = torch.nn.Conv1d(n_in, width, 3, padding=1)
                self.c2 = torch.nn.Conv1d(width, width, 3, padding=2, dilation=2)
            self.out = torch.nn.Linear(width, 1)

        def forward(self, seq):
            if self.mode == "tcn":
                h = torch.relu(self.c1(seq.transpose(1, 2)))
                h = torch.relu(self.c2(h)).mean(dim=2)
            else:
                out, _ = self.rnn(seq)
                h = out[:, -1, :]
            return self.out(h).squeeze(1)

    if kind == "mlp":
        return torch.nn.Sequential(torch.nn.Linear(n_in, width), torch.nn.ReLU(), torch.nn.Linear(width, 1))
    if kind == "residual":
        return Residual()
    return Seq(kind)


def forward_net(net, batch):
    pred = net(batch)
    return pred.squeeze(-1) if pred.ndim > 1 else pred


def predict_torch(fitted, x, groups, times):
    import torch

    xs = fitted["scaler"].transform(x).astype(np.float32)
    src = torch.tensor(sequences_from(xs, groups, times) if fitted["kind"] in {"gru", "lstm", "tcn"} else xs)
    fitted["net"].eval()
    with torch.no_grad():
        raw = forward_net(fitted["net"], src).numpy()
    pred = np.expm1(raw) if fitted["loss"] == "log1p_mse" else raw * fitted["y_std"] + fitted["y_mean"]
    return np.maximum(pred, 0.0)


def fit_aft(x, time, event):
    from scipy.optimize import minimize
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    xs = np.column_stack([np.ones(len(x)), scaler.transform(x)])
    time = np.clip(time, 1.0, None)

    def nll(theta):
        beta, log_k = theta[:-1], np.clip(theta[-1], -2, 3)
        k = np.exp(log_k)
        log_lam = np.clip(xs @ beta, -8, 12)
        z = np.exp(np.clip(k * (np.log(time) - log_lam), -20, 20))
        ll = -z + event * (log_k - log_lam + (k - 1.0) * (np.log(time) - log_lam))
        return -float(np.mean(ll))

    start = np.zeros(xs.shape[1] + 1)
    start[0] = np.log(np.median(time))
    start[-1] = np.log(1.5)
    result = minimize(nll, start, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return {"scaler": scaler, "theta": result.x}


def predict_aft(fitted, x):
    beta, log_k = fitted["theta"][:-1], np.clip(fitted["theta"][-1], -2, 3)
    k = np.exp(log_k)
    xs = np.column_stack([np.ones(len(x)), fitted["scaler"].transform(x)])
    lam = np.exp(np.clip(xs @ beta, -8, 12))
    return lam * (np.log(2.0) ** (1.0 / k))


def survival_table(data, columns, cell_set):
    """Landmark rows. Censored rows use the time until the last observation, not the pseudo EOL."""
    keep = _mask(data["g_obs"], cell_set)
    x = data["x_obs"][keep][:, columns]
    time = data["y_obs"][keep]
    event = np.ones(len(time))
    groups = data["g_obs"][keep]
    times = data["t_obs"][keep]
    keep_c = _mask(data["g_cen"], cell_set)
    if int(keep_c.sum()):
        x = np.vstack([x, data["x_cen"][keep_c][:, columns]])
        remaining = np.array([data["last_of"][group] - t for group, t in zip(data["g_cen"][keep_c], data["t_cen"][keep_c])])
        time = np.concatenate([time, remaining])
        event = np.concatenate([event, np.zeros(int(keep_c.sum()))])
        groups = np.concatenate([groups, data["g_cen"][keep_c]])
        times = np.concatenate([times, data["t_cen"][keep_c]])
    return x, time, event, groups, times


def fit_sksurv(kind, x, time, event, seed):
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
    from sksurv.util import Surv

    y = Surv.from_arrays(event.astype(bool), np.clip(time, 1.0, None))
    if kind == "rsf":
        model = RandomSurvivalForest(n_estimators=80, max_depth=12, min_samples_leaf=5, random_state=seed, n_jobs=1)
    else:
        model = GradientBoostingSurvivalAnalysis(n_estimators=80, learning_rate=0.05, max_depth=3, random_state=seed)
    model.fit(x, y)
    return model


def median_from_survival(surv):
    medians = []
    defined = []
    for fn in surv:
        below = np.flatnonzero(fn.y <= 0.5)
        if len(below) == 0:
            medians.append(float(fn.x[-1]))
            defined.append(False)
        else:
            medians.append(float(fn.x[below[0]]))
            defined.append(True)
    return np.asarray(medians), np.asarray(defined)


def interval_from_residuals(pred, q):
    q = np.asarray(q, dtype=np.float64)
    return np.maximum(pred - q, 0.0), pred + q


def split_q(pred_cal, y_cal):
    return float(np.quantile(np.abs(y_cal - pred_cal), 0.95))


def split_conformal_with_fitter(data, columns, fold_of, fitter, model_name, n_folds=5):
    ys, los, his, gs = [], [], [], []
    for fold in range(n_folds):
        test_cells = {cid for cid, value in fold_of.items() if value == fold}
        train_cells = [cid for cid in fold_of if cid not in test_cells]
        observed = [cid for cid in train_cells if data["eol_of"].get(cid) is not None]
        rng = np.random.default_rng(11)
        order = sorted(observed)
        rng.shuffle(order)
        cal_cells = set(order[:max(1, int(round(len(order) * 0.2)))])
        fit_cells = [cid for cid in train_cells if cid not in cal_cells]
        fitted = fitter.fit_call(fit_cells)
        cal = np.flatnonzero(_mask(data["g_obs"], cal_cells))
        te = np.flatnonzero(_mask(data["g_obs"], test_cells))
        pred_cal = np.asarray(fitter.predict_call(fitted, data["x_obs"][cal][:, columns], data["g_obs"][cal], data["t_obs"][cal]), dtype=float)
        pred = np.asarray(fitter.predict_call(fitted, data["x_obs"][te][:, columns], data["g_obs"][te], data["t_obs"][te]), dtype=float)
        lo, hi = interval_from_residuals(pred, split_q(pred_cal, data["y_obs"][cal]))
        ys.append(data["y_obs"][te])
        los.append(lo)
        his.append(hi)
        gs.append(data["g_obs"][te])
        del fitted
        garbage.collect()
    stats = coverage_stats(np.concatenate(ys), np.concatenate(los), np.concatenate(his), np.concatenate(gs))
    return {"model": model_name, "method": "split_conformal", "used_for_adoption": True, **stats}


def bin_q(pred_cal, y_cal, pred_te):
    resid = np.abs(y_cal - pred_cal)
    global_q = float(np.quantile(resid, 0.95))
    edges = np.unique(np.quantile(pred_cal, [0.0, 1 / 3, 2 / 3, 1.0]))
    if len(edges) < 3:
        return np.full(len(pred_te), global_q)
    bins_cal = np.digitize(pred_cal, edges[1:-1], right=True)
    bins_te = np.digitize(pred_te, edges[1:-1], right=True)
    out = np.full(len(pred_te), global_q)
    for bin_id in np.unique(bins_te):
        take = resid[bins_cal == bin_id]
        if len(take) >= 20:
            out[bins_te == bin_id] = float(np.quantile(take, 0.95))
    return out


def coverage_stats(y, lo, hi, groups):
    inside = (y >= lo) & (y <= hi)
    out = {"coverage_95": float(inside.mean()), "mean_width": float(np.mean(hi - lo))}
    for name, mask in (("0-1000", y < 1000), ("1000-3000", (y >= 1000) & (y < 3000)), ("3000+", y >= 3000)):
        out[f"coverage_{name}"] = float(inside[mask].mean()) if mask.any() else None
    by_batch = {}
    for batch in sorted({group.split("_")[0] for group in groups}):
        mask = np.array([group.split("_")[0] == batch for group in groups])
        by_batch[batch] = float(inside[mask].mean()) if mask.any() else None
    out["coverage_by_batch"] = by_batch
    return out


def cell_level_index(groups, times):
    chosen = {}
    for index, (group, t) in enumerate(zip(groups, times)):
        if group not in chosen or abs(float(t) - 2000) < abs(chosen[group][0] - 2000):
            chosen[group] = (float(t), index)
    return np.array([row[1] for row in chosen.values()])


def complete_case_brier(time, event, pred_median, horizon=1000.0):
    known = (time > horizon) | ((event == 1) & (time <= horizon))
    if int(known.sum()) == 0:
        return None
    happened = ((event == 1) & (time <= horizon)).astype(float)
    predicted = (pred_median <= horizon).astype(float)
    return float(np.mean((predicted[known] - happened[known]) ** 2))


def evaluate_point(data, columns, fold_of, n_folds, fitter, batch=False):
    errors, truths = [], []
    early_hit = early_n = 0
    group_key = (lambda cid: cid.split("_")[0]) if batch else (lambda cid: fold_of[cid])
    labels = sorted({group_key(cid) for cid in fold_of}) if batch else list(range(n_folds))
    for label in labels:
        test_cells = {cid for cid in fold_of if group_key(cid) == label}
        train_cells = [cid for cid in fold_of if cid not in test_cells]
        te = _mask(data["g_obs"], test_cells)
        if int(te.sum()) == 0 or len(train_cells) < 5:
            continue
        fitted, pred = fitter(train_cells, data["x_obs"][te][:, columns], data["g_obs"][te], data["t_obs"][te])
        errors.append(np.abs(pred - data["y_obs"][te]))
        truths.append(data["y_obs"][te])
        if len(data["t_early"]):
            early_cells = _mask(data["g_early"], test_cells)
            if int(early_cells.sum()):
                early_pred = fitter.predict_early(fitted, data["x_early"][early_cells][:, columns], data["g_early"][early_cells], data["t_early"][early_cells])
                for t, group, value in zip(data["t_early"][early_cells], data["g_early"][early_cells], early_pred):
                    early_n += 1
                    if float(t + value) < data["last_of"][str(group)]:
                        early_hit += 1
        del fitted
        garbage.collect()
    err = np.concatenate(errors)
    truth = np.concatenate(truths)
    return {"mae": float(err.mean()), "bins": bin_mae(err, truth), "early": (early_hit / early_n) if early_n else None, "n": int(len(err))}


class Fitter:
    def __init__(self, fit_call, predict_call):
        self.fit_call = fit_call
        self.predict_call = predict_call

    def __call__(self, train_cells, x_te, g_te, t_te):
        fitted = self.fit_call(train_cells)
        return fitted, self.predict_call(fitted, x_te, g_te, t_te)

    def predict_early(self, fitted, x, g, t):
        return self.predict_call(fitted, x, g, t)


def main():
    import json
    config = load_config()
    safety = check_disk()
    print("safety", round(safety["free_fraction"], 3), flush=True)
    rul = load_rul()
    npz, meta = build_samples(rul, Path(config["cycles_csv"]))
    data = prepare(npz, meta)
    inner = folds_of(data["cells"], int(config["seed_inner"]), 3)
    outer = folds_of(data["cells"], int(config["seed_outer"]), 5)
    write_json(HERE / "results" / "rul" / "folds.json", {"inner_seed": 7, "inner_folds": 3, "outer_seed": 0, "outer_folds": 5, "outer": outer})

    ablation = []
    v1 = next(row for row in ET_GRID if row["name"] == "v1")
    for name, columns in FEATURE_SETS.items():
        mae, bins = point_mae(data, columns, inner, 3, v1)
        ablation.append({"features": name, "inner_mae": mae, "bins": bins, "hyperparameters": "v1"})
        print("ablation", name, round(mae, 2), flush=True)
        garbage.collect()
    ablation.sort(key=lambda row: row["inner_mae"])
    selected_features = ablation[0]["features"]
    columns = FEATURE_SETS[selected_features]
    write_json(HERE / "results" / "rul" / "feature_ablation.json", {"rows": ablation, "selected_on_inner": selected_features})
    update_status("rul_feature_ablation", "COMPLETED", result="results/rul/feature_ablation.json")

    search = []
    for params in ET_GRID:
        try:
            mae, bins = point_mae(data, columns, inner, 3, params)
            row = {"name": params["name"], "inner_mae": mae, "bins": bins, "params": params, "status": "COMPLETED"}
        except Exception as exc:
            row = {"name": params["name"], "status": "FAILED", "error": str(exc)}
        search.append(row)
        print("et", row["name"], row.get("inner_mae"), row["status"], flush=True)
        garbage.collect()
    ranked = [row for row in search if row["status"] == "COMPLETED"]
    ranked.sort(key=lambda row: row["inner_mae"])
    winner = ranked[0]
    write_json(HERE / "results" / "rul" / "et_search.json", {"features": selected_features, "rows": search, "selected_on_inner": winner["name"]})
    update_status("rul_extra_trees_search", "COMPLETED", result="results/rul/et_search.json", command="python src/rul_v2.py")

    def et_fitter(params):
        def fit_call(train_cells):
            x, y, w = stack_train(data, columns, train_cells, params["censored_weight"])
            return fit_et(params, x, y, w, 0)
        return Fitter(fit_call, lambda fitted, x, g, t: predict_et(fitted, x))

    # Torch loss is chosen on the MLP only. Other nets reuse that loss.
    loss_rows = []
    epochs, patience = int(config["search_budget"]["torch_max_epochs"]), int(config["search_budget"]["torch_patience"])
    for loss_name in config["search_budget"]["torch_losses"]:
        def fit_call(train_cells, loss_name=loss_name):
            keep = _mask(data["g_obs"], train_cells)
            keep_c = _mask(data["g_cen"], train_cells)
            x = np.vstack([data["x_obs"][keep][:, columns], data["x_cen"][keep_c][:, columns]])
            y = np.concatenate([data["y_obs"][keep], data["y_cen"][keep_c]])
            groups = np.concatenate([data["g_obs"][keep], data["g_cen"][keep_c]])
            times = np.concatenate([data["t_obs"][keep], data["t_cen"][keep_c]])
            censored = np.concatenate([np.zeros(int(keep.sum()), dtype=bool), np.ones(int(keep_c.sum()), dtype=bool)])
            return fit_torch_point("mlp", x, y, groups, times, 0, loss_name, epochs, patience, 0.25, censored)
        fitter = Fitter(fit_call, lambda fitted, x, g, t: predict_torch(fitted, x, g, t))
        try:
            score = evaluate_point(data, columns, inner, 3, fitter, batch=False)
            loss_rows.append({"loss": loss_name, "inner_mae": score["mae"], "status": "COMPLETED"})
        except Exception as exc:
            loss_rows.append({"loss": loss_name, "status": "FAILED", "error": str(exc)})
        print("torch loss", loss_rows[-1], flush=True)
        garbage.collect()
    good_losses = [row for row in loss_rows if row["status"] == "COMPLETED"]
    chosen_loss = min(good_losses, key=lambda row: row["inner_mae"])["loss"] if good_losses else None
    write_json(HERE / "results" / "rul" / "torch_loss.json", {"rows": loss_rows, "selected_on_inner_mlp": chosen_loss})

    candidates = {
        "extra_trees_v1_base": ("base", v1, "extra_trees"),
        f"extra_trees_{winner['name']}": (selected_features, winner["params"], "extra_trees"),
        "random_forest": (selected_features, {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 2, "min_samples_split": 2, "max_features": 1.0, "censored_weight": 0.25}, "random_forest"),
    }
    inner_family = [{"name": "extra_trees_" + winner["name"], "inner_mae": winner["inner_mae"]}]
    # V1 on its own feature set, scored on the same inner folds for the candidate comparison.
    v1_inner, _ = point_mae(data, FEATURE_SETS["base"], inner, 3, v1)
    inner_family.append({"name": "extra_trees_v1_base", "inner_mae": v1_inner})

    def tree_fitter(kind, params, cols):
        def fit_call(train_cells):
            x, y, w = stack_train(data, cols, train_cells, params.get("censored_weight", 1.0))
            return fit_tree(kind, params, x, y, w, 0)
        return Fitter(fit_call, lambda fitted, x, g, t: predict_generic(fitted, x))

    def boost_fitter(kind, cols):
        def fit_call(train_cells):
            keep = _mask(data["g_obs"], train_cells)
            keep_c = _mask(data["g_cen"], train_cells)
            weight = np.concatenate([np.ones(int(keep.sum())), np.full(int(keep_c.sum()), 0.25)])
            x = np.vstack([data["x_obs"][keep][:, cols], data["x_cen"][keep_c][:, cols]])
            y = np.concatenate([data["y_obs"][keep], data["y_cen"][keep_c]])
            # Boosting libraries used here take no sample weight in this runner; censored rows stay in the fit.
            del weight
            return fit_boost(kind, x, y, 0)
        return Fitter(fit_call, lambda fitted, x, g, t: predict_generic(fitted, x))

    def torch_fitter(kind, cols):
        def fit_call(train_cells):
            keep = _mask(data["g_obs"], train_cells)
            keep_c = _mask(data["g_cen"], train_cells)
            x = np.vstack([data["x_obs"][keep][:, cols], data["x_cen"][keep_c][:, cols]])
            y = np.concatenate([data["y_obs"][keep], data["y_cen"][keep_c]])
            groups = np.concatenate([data["g_obs"][keep], data["g_cen"][keep_c]])
            times = np.concatenate([data["t_obs"][keep], data["t_cen"][keep_c]])
            censored = np.concatenate([np.zeros(int(keep.sum()), dtype=bool), np.ones(int(keep_c.sum()), dtype=bool)])
            return fit_torch_point(kind, x, y, groups, times, 0, chosen_loss, epochs, patience, 0.25, censored)
        return Fitter(fit_call, lambda fitted, x, g, t: predict_torch(fitted, x, g, t))

    def aft_fitter(cols):
        def fit_call(train_cells):
            x, time, event, _, _ = survival_table(data, cols, train_cells)
            return fit_aft(x, time, event)
        return Fitter(fit_call, lambda fitted, x, g, t: predict_aft(fitted, x))

    family_fitters = {}
    for kind in ("lightgbm", "xgboost", "catboost"):
        try:
            __import__(kind if kind != "lightgbm" else "lightgbm")
            family_fitters[kind] = boost_fitter(kind, columns)
        except Exception as exc:
            update_status(f"rul_{kind}", "BLOCKED", error=str(exc))
    if chosen_loss:
        for kind in ("mlp", "residual", "gru", "lstm", "tcn"):
            family_fitters[f"torch_{kind}"] = torch_fitter(kind, columns)
    family_fitters["weibull_aft"] = aft_fitter(columns)
    try:
        import sksurv.ensemble  # noqa: F401
        def sk_fitter(kind, cols):
            def fit_call(train_cells):
                x, time, event, _, _ = survival_table(data, cols, train_cells)
                return fit_sksurv(kind, x, time, event, 0)
            def predict_call(fitted, x, g, t):
                med, defined = median_from_survival(fitted.predict_survival_function(x))
                # An undefined median is a lower bound, not a point RUL. MAE uses defined rows only.
                return med, defined
            return fit_call, predict_call
        family_fitters["random_survival_forest"] = sk_fitter("rsf", columns)
        family_fitters["gradient_boosting_survival"] = sk_fitter("gbsa", columns)
    except Exception as exc:
        update_status("rul_sksurv", "BLOCKED", error=str(exc), reason="scikit-survival is not importable. Weibull AFT and the discrete-time hazard net still run.")

    # Inner scores decide the single adoption candidate. Outer scores are confirmation and the comparison table.
    inner_rows = list(inner_family)
    for name, fitter in family_fitters.items():
        if name.startswith("random_survival") or name.startswith("gradient_boosting_survival"):
            continue
        try:
            score = evaluate_point(data, FEATURE_SETS["base"] if name == "extra_trees_v1_base" else columns, inner, 3, fitter)
            inner_rows.append({"name": name, "inner_mae": score["mae"], "status": "COMPLETED"})
        except Exception as exc:
            inner_rows.append({"name": name, "status": "FAILED", "error": str(exc)})
        print("inner", inner_rows[-1]["name"], inner_rows[-1].get("inner_mae"), inner_rows[-1].get("status", "COMPLETED"), flush=True)
        garbage.collect()
    try:
        rf_params = candidates["random_forest"][1]
        rf_score = evaluate_point(data, columns, inner, 3, tree_fitter("random_forest", rf_params, columns))
        inner_rows.append({"name": "random_forest", "inner_mae": rf_score["mae"], "status": "COMPLETED"})
    except Exception as exc:
        inner_rows.append({"name": "random_forest", "status": "FAILED", "error": str(exc)})
    print("inner random_forest", inner_rows[-1].get("inner_mae"), flush=True)
    usable = [row for row in inner_rows if "inner_mae" in row]
    candidate_name = min(usable, key=lambda row: row["inner_mae"])["name"]
    write_json(HERE / "results" / "rul" / "inner_ranking.json", {"rows": inner_rows, "candidate_selected_before_outer": candidate_name})

    # A discrete-time censored hazard net. Its median is comparable only where it is defined inside the bin grid.
    hazard_status = {"status": "COMPLETED"}
    try:
        hazard_inner = hazard_mae(data, columns, inner, 3, epochs, patience)
        hazard_status["inner_mae"] = hazard_inner
        print("hazard inner", hazard_inner, flush=True)
    except Exception as exc:
        hazard_status = {"status": "FAILED", "error": str(exc)}
    write_json(HERE / "results" / "rul" / "hazard.json", hazard_status)

    print("candidate", candidate_name, flush=True)
    outer_rows = []
    # Outer table. Adoption later reads only the candidate row.
    outer_jobs = {
        "extra_trees_v1_base": et_fitter(v1) if False else tree_fitter("extra_trees", v1, FEATURE_SETS["base"]),
        "extra_trees_" + winner["name"]: tree_fitter("extra_trees", winner["params"], columns),
        "random_forest": tree_fitter("random_forest", candidates["random_forest"][1], columns),
    }
    for name, fitter in family_fitters.items():
        if not isinstance(fitter, tuple):
            outer_jobs[name] = fitter
    for name, fitter in outer_jobs.items():
        cols = FEATURE_SETS["base"] if name == "extra_trees_v1_base" else columns
        try:
            score = evaluate_point(data, cols, outer, 5, fitter, batch=False)
            row = {"name": name, "status": "COMPLETED", "cell_mae": score["mae"], "bins": score["bins"], "early": score["early"], "n": score["n"]}
            needs_batch = name in {candidate_name, "extra_trees_v1_base"} or (score["mae"] < float(config["v1_et_cell_mae"]) and not name.startswith("torch_"))
            if name.startswith("torch_") and (name == candidate_name or score["mae"] < float(config["v1_et_cell_mae"])):
                needs_batch = True
            if needs_batch:
                batch_score = evaluate_point(data, cols, outer, 5, fitter, batch=True)
                row["batch_mae"] = batch_score["mae"]
                row["batch_early"] = batch_score["early"]
            else:
                row["batch_mae"] = None
                row["batch_skipped_reason"] = "Cell MAE did not beat the V1 Extra Trees reference, and this model is not the inner-fold candidate."
        except Exception as exc:
            row = {"name": name, "status": "FAILED", "error": str(exc)}
        outer_rows.append(row)
        write_json(HERE / "results" / "rul" / "outer.json", outer_rows)
        print("outer", name, row.get("cell_mae"), row.get("batch_mae"), row["status"], flush=True)
        update_status(f"rul_outer_{name}", row["status"], cell_mae=row.get("cell_mae"), error=row.get("error"))
        garbage.collect()

    # Survival scores that need sksurv's own risk, plus C-index and Brier, on the outer folds.
    survival_rows = []
    for kind in ("rsf", "gbsa"):
        if f"random_survival_forest" if kind == "rsf" else "gradient_boosting_survival" not in family_fitters and kind == "rsf":
            pass
        key = "random_survival_forest" if kind == "rsf" else "gradient_boosting_survival"
        if key not in family_fitters:
            survival_rows.append({"name": key, "status": "BLOCKED"})
            continue
        fit_call, predict_call = family_fitters[key]
        try:
            survival_rows.append(sksurv_outer(data, columns, outer, kind, fit_call, predict_call))
        except Exception as exc:
            survival_rows.append({"name": key, "status": "FAILED", "error": str(exc)})
        print("survival", survival_rows[-1], flush=True)
    # Cell-level one-row Weibull numbers are already in the landmark outer row. Add C-index there.
    try:
        survival_rows.append(aft_outer_metrics(data, columns, outer))
    except Exception as exc:
        survival_rows.append({"name": "weibull_aft_metrics", "status": "FAILED", "error": str(exc)})
    write_json(HERE / "results" / "rul" / "survival.json", survival_rows)

    interval_rows = interval_study(data, columns, inner, candidate_name, winner, v1, selected_features)
    write_json(HERE / "results" / "rul" / "intervals_inner.json", interval_rows)
    candidate_intervals = [row for row in interval_rows if row["model"] == candidate_name]
    qualified = [row for row in candidate_intervals if row.get("coverage_95") is not None and row["coverage_95"] >= 0.949]
    if qualified:
        chosen_interval = min(qualified, key=lambda row: row["mean_width"])["method"]
    else:
        chosen_interval = "split_conformal"
    outer_intervals = interval_outer(data, columns, outer, chosen_interval, candidate_name, winner, v1, selected_features)
    if not any(row["model"] == candidate_name and row["method"] == chosen_interval for row in outer_intervals):
        fitter = outer_jobs[candidate_name]
        cols = FEATURE_SETS["base"] if candidate_name == "extra_trees_v1_base" else columns
        outer_intervals.append(split_conformal_with_fitter(data, cols, outer, fitter, candidate_name))
    write_json(HERE / "results" / "rul" / "intervals_outer.json", {"chosen_on_inner": chosen_interval, "rule": config["interval_select_rule"], "rows": outer_intervals})

    candidate = next(row for row in outer_rows if row["name"] == candidate_name)
    interval = next(row for row in outer_intervals if row["method"] == chosen_interval and row["model"] == candidate_name)
    passes = (
        candidate.get("status") == "COMPLETED"
        and candidate["cell_mae"] < float(config["v1_et_cell_mae"])
        and candidate.get("batch_mae") is not None
        and candidate["batch_mae"] <= float(config["v1_et_batch_mae"])
        and (candidate.get("early") or 1) <= 0.034
        and interval["coverage_95"] >= 0.949
        and interval["mean_width"] <= float(config["v1_gpr_width"])
    )
    selection = {
        "candidate_from_inner": candidate_name,
        "candidate_outer": candidate,
        "interval_method_from_inner": chosen_interval,
        "interval_outer": interval,
        "passes_predeclared_rule": bool(passes),
        "recommended": candidate_name if passes else "extra_trees_v1",
        "rule": config["rul_adopt_rule"],
        "goals_not_guarantees": config["goals_not_guarantees"],
        "v1_numbers_not_recomputed_as_the_rule_thresholds": {
            "cell_mae": config["v1_et_cell_mae"], "batch_mae": config["v1_et_batch_mae"],
            "coverage": config["v1_et_coverage"], "early": config["v1_et_early"], "width": config["v1_et_width"],
        },
    }
    write_json(HERE / "results" / "rul" / "selection.json", selection)
    save_full_fit(data, columns, winner["params"] if selection["recommended"].startswith("extra_trees_") and selection["recommended"] != "extra_trees_v1" else v1, selection)
    update_status("rul_selection", "COMPLETED", recommended=selection["recommended"], passes=bool(passes))
    print("recommended", selection["recommended"], "passes", passes, flush=True)


def hazard_mae(data, columns, fold_of, n_folds, epochs, patience):
    errors = []
    for fold in range(n_folds):
        test_cells = {cid for cid, value in fold_of.items() if value == fold}
        train_cells = [cid for cid in fold_of if cid not in test_cells]
        x, time, event, groups, times = survival_table(data, columns, train_cells)
        fitted = fit_hazard(x, time, event, groups, 0, epochs, patience)
        te = _mask(data["g_obs"], test_cells)
        pred, defined = predict_hazard(fitted, data["x_obs"][te][:, columns])
        if defined.any():
            errors.append(np.abs(pred[defined] - data["y_obs"][te][defined]))
    return float(np.concatenate(errors).mean()) if errors else None


def fit_hazard(x, time, event, groups, seed, epochs, patience):
    import torch
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(seed)
    edges = np.arange(0, 20000 + 250, 250, dtype=np.float64)
    scaler = StandardScaler().fit(x)
    xs = torch.tensor(scaler.transform(x), dtype=torch.float32)
    bin_id = np.digitize(time, edges[1:], right=True)
    bin_id = np.clip(bin_id, 0, len(edges) - 2)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, len(edges) - 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    yb = torch.tensor(bin_id, dtype=torch.long)
    ev = torch.tensor(event, dtype=torch.float32)
    best, state, wait = 1e18, None, 0
    rng = np.random.default_rng(seed)
    cells = np.array(sorted(set(groups.tolist())))
    rng.shuffle(cells)
    hold = set(cells[:max(1, int(len(cells) * 0.15))].tolist())
    fit_m = torch.tensor([group not in hold for group in groups])
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = hazard_loss(net(xs[fit_m]), yb[fit_m], ev[fit_m])
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            val = float(hazard_loss(net(xs[~fit_m]), yb[~fit_m], ev[~fit_m])) if int((~fit_m).sum()) else float(loss)
        if val < best:
            best, wait = val, 0
            state = {key: value.detach().clone() for key, value in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return {"net": net, "scaler": scaler, "edges": edges}


def hazard_loss(logits, bin_id, event):
    import torch

    log_h = torch.nn.functional.logsigmoid(logits)
    log_s = torch.nn.functional.logsigmoid(-logits)
    idx = torch.arange(logits.shape[1], device=logits.device)
    before = idx[None, :] < bin_id[:, None]
    at = idx[None, :] == bin_id[:, None]
    through = idx[None, :] <= bin_id[:, None]
    event_ll = (log_s * before).sum(1) + (log_h * at).sum(1)
    censored_ll = (log_s * through).sum(1)
    return -(event * event_ll + (1.0 - event) * censored_ll).mean()


def predict_hazard(fitted, x):
    import torch

    xs = torch.tensor(fitted["scaler"].transform(x), dtype=torch.float32)
    with torch.no_grad():
        hazard = torch.sigmoid(fitted["net"](xs)).numpy()
    survival = np.cumprod(1.0 - hazard, axis=1)
    med = np.full(len(x), np.nan)
    defined = np.zeros(len(x), dtype=bool)
    for index, curve in enumerate(survival):
        below = np.flatnonzero(curve <= 0.5)
        if len(below):
            med[index] = float(fitted["edges"][below[0] + 1])
            defined[index] = True
    return med, defined


def sksurv_outer(data, columns, fold_of, kind, fit_call, predict_call):
    from sksurv.metrics import concordance_index_censored

    abs_err, c_events, c_times, c_risk = [], [], [], []
    briers = []
    defined_rate = []
    for fold in range(5):
        test_cells = {cid for cid, value in fold_of.items() if value == fold}
        train_cells = [cid for cid in fold_of if cid not in test_cells]
        fitted = fit_call(train_cells)
        te = _mask(data["g_obs"], test_cells)
        med, defined = predict_call(fitted, data["x_obs"][te][:, columns], data["g_obs"][te], data["t_obs"][te])
        defined_rate.append(float(defined.mean()))
        if defined.any():
            abs_err.append(np.abs(med[defined] - data["y_obs"][te][defined]))
        x, time, event, groups, times = survival_table(data, columns, test_cells)
        risk = fitted.predict(x)
        one = cell_level_index(groups, times)
        c_events.append(event[one].astype(bool))
        c_times.append(time[one])
        c_risk.append(risk[one])
        briers.append(complete_case_brier(time[one], event[one], median_from_survival(fitted.predict_survival_function(x[one]))[0]))
        del fitted
        garbage.collect()
    c_index = concordance_index_censored(np.concatenate(c_events), np.concatenate(c_times), np.concatenate(c_risk))[0]
    return {
        "name": "random_survival_forest" if kind == "rsf" else "gradient_boosting_survival",
        "status": "COMPLETED",
        "cell_mae_where_median_defined": float(np.concatenate(abs_err).mean()) if abs_err else None,
        "median_defined_rate": float(np.mean(defined_rate)),
        "c_index_one_landmark_per_cell": float(c_index),
        "complete_case_brier_1000": float(np.nanmean(np.array(briers, dtype=float))),
        "brier_definition": "One landmark per cell near cycle 2000. Samples censored before 1000 cycles are excluded. This is not IPCW.",
        "rul_definition": "Median of the predicted survival curve of remaining cycles. If the curve stays above 0.5 through the model horizon, no point RUL is invented and that row is left out of MAE.",
    }


def aft_outer_metrics(data, columns, fold_of):
    from sklearn.preprocessing import StandardScaler

    events, times, risks, briers = [], [], [], []
    for fold in range(5):
        test_cells = {cid for cid, value in fold_of.items() if value == fold}
        train_cells = [cid for cid in fold_of if cid not in test_cells]
        x, time, event, groups, t = survival_table(data, columns, train_cells)
        fitted = fit_aft(x, time, event)
        xt, tt, et, gt, lt = survival_table(data, columns, test_cells)
        pred = predict_aft(fitted, xt)
        one = cell_level_index(gt, lt)
        events.append(et[one].astype(bool))
        times.append(tt[one])
        risks.append(-pred[one])
        briers.append(complete_case_brier(tt[one], et[one], pred[one]))
    try:
        from sksurv.metrics import concordance_index_censored
        c_index = float(concordance_index_censored(np.concatenate(events), np.concatenate(times), np.concatenate(risks))[0])
    except Exception:
        c_index = None
    return {
        "name": "weibull_aft", "status": "COMPLETED", "c_index_one_landmark_per_cell": c_index,
        "complete_case_brier_1000": float(np.nanmean(np.array(briers, dtype=float))),
        "rul_definition": "Weibull AFT median remaining life, lambda * (ln 2)^(1/k), with log lambda linear in the landmark features. Censored likelihood uses the time to the last observation. No pseudo EOL is used.",
        "scaler_note": StandardScaler.__name__,
    }


def interval_predictions(data, columns, train_cells, test_index, params, method):
    obs_train = [cid for cid in train_cells if data["eol_of"].get(cid) is not None]
    rng = np.random.default_rng(11)
    order = sorted(obs_train)
    rng.shuffle(order)
    if method == "quantile_hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler
        keep = _mask(data["g_obs"], train_cells)
        scaler = StandardScaler().fit(data["x_obs"][keep][:, columns])
        xs = scaler.transform(data["x_obs"][keep][:, columns])
        y = data["y_obs"][keep]
        models = {}
        for label, q in (("lo", 0.025), ("mid", 0.5), ("hi", 0.975)):
            model = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=120, learning_rate=0.08, max_depth=6, random_state=0)
            model.fit(xs, y)
            models[label] = model
        te = scaler.transform(data["x_obs"][test_index][:, columns])
        mid = np.maximum(models["mid"].predict(te), 0.0)
        lo = models["lo"].predict(te)
        hi = models["hi"].predict(te)
        return mid, np.minimum(lo, hi), np.maximum(lo, hi)
    if method == "cross_conformal":
        parts = np.array_split(order, 3)
        oof_pred = []
        oof_y = []
        for hold_i, hold in enumerate(parts):
            fit_cells = [cid for cid in train_cells if cid not in set(hold)]
            x, y, w = stack_train(data, columns, fit_cells, params["censored_weight"])
            cal = _mask(data["g_obs"], set(hold))
            if int(cal.sum()) == 0:
                continue
            pred = predict_et(fit_et(params, x, y, w, 0), data["x_obs"][cal][:, columns])
            oof_pred.append(pred)
            oof_y.append(data["y_obs"][cal])
        q = split_q(np.concatenate(oof_pred), np.concatenate(oof_y))
        x, y, w = stack_train(data, columns, train_cells, params["censored_weight"])
        pred = predict_et(fit_et(params, x, y, w, 0), data["x_obs"][test_index][:, columns])
        lo, hi = interval_from_residuals(pred, q)
        return pred, lo, hi
    cal_n = max(1, int(len(order) * 0.2))
    cal_cells = set(order[:cal_n])
    fit_cells = [cid for cid in train_cells if cid not in cal_cells]
    x, y, w = stack_train(data, columns, fit_cells, params["censored_weight"])
    fitted = fit_et(params, x, y, w, 0)
    cal = _mask(data["g_obs"], cal_cells)
    pred_cal = predict_et(fitted, data["x_obs"][cal][:, columns])
    pred = predict_et(fitted, data["x_obs"][test_index][:, columns])
    if method == "bin_conformal":
        q = bin_q(pred_cal, data["y_obs"][cal], pred)
    else:
        q = split_q(pred_cal, data["y_obs"][cal])
    lo, hi = interval_from_residuals(pred, q)
    return pred, lo, hi


def interval_study(data, columns, fold_of, candidate_name, winner, v1, selected_features):
    rows = []
    specs = interval_specs(candidate_name, winner, v1, selected_features)
    for spec in specs:
        cols = FEATURE_SETS[spec["features"]]
        ys, los, his, gs = [], [], [], []
        for fold in range(3):
            test_cells = {cid for cid, value in fold_of.items() if value == fold}
            train_cells = [cid for cid in fold_of if cid not in test_cells]
            te = np.flatnonzero(_mask(data["g_obs"], test_cells))
            _, lo, hi = interval_predictions(data, cols, train_cells, te, spec["params"], spec["method"])
            ys.append(data["y_obs"][te])
            los.append(lo)
            his.append(hi)
            gs.append(data["g_obs"][te])
        stats = coverage_stats(np.concatenate(ys), np.concatenate(los), np.concatenate(his), np.concatenate(gs))
        rows.append({"model": spec["model"], "method": spec["method"], **stats})
        print("interval inner", spec["model"], spec["method"], round(stats["coverage_95"], 3), round(stats["mean_width"], 1), flush=True)
    return rows


def interval_specs(candidate_name, winner, v1, selected_features):
    specs = []
    models = [("extra_trees_v1_base", v1, "base")]
    if candidate_name.startswith("extra_trees_") and candidate_name != "extra_trees_v1_base":
        models.append((candidate_name, winner["params"], selected_features))
    for model, params, features in models:
        for method in ("split_conformal", "cross_conformal", "bin_conformal", "quantile_hgb"):
            specs.append({"model": model, "params": params, "features": features, "method": method})
    return specs


def interval_outer(data, columns, fold_of, chosen_interval, candidate_name, winner, v1, selected_features):
    rows = []
    wanted = []
    for spec in interval_specs(candidate_name, winner, v1, selected_features):
        if spec["method"] == chosen_interval or spec["method"] == "split_conformal":
            wanted.append(spec)
    seen = set()
    for spec in wanted:
        key = (spec["model"], spec["method"])
        if key in seen:
            continue
        seen.add(key)
        cols = FEATURE_SETS[spec["features"]]
        ys, los, his, gs = [], [], [], []
        for fold in range(5):
            test_cells = {cid for cid, value in fold_of.items() if value == fold}
            train_cells = [cid for cid in fold_of if cid not in test_cells]
            te = np.flatnonzero(_mask(data["g_obs"], test_cells))
            _, lo, hi = interval_predictions(data, cols, train_cells, te, spec["params"], spec["method"])
            ys.append(data["y_obs"][te])
            los.append(lo)
            his.append(hi)
            gs.append(data["g_obs"][te])
        stats = coverage_stats(np.concatenate(ys), np.concatenate(los), np.concatenate(his), np.concatenate(gs))
        rows.append({"model": spec["model"], "method": spec["method"], "used_for_adoption": spec["method"] == chosen_interval and spec["model"] == candidate_name, **stats})
    return rows


def save_full_fit(data, columns, params, selection):
    import joblib

    x, y, w = stack_train(data, columns, data["cells"], params["censored_weight"])
    fitted = fit_et(params, x, y, w, 0)
    target = HERE / "models" / "rul"
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fitted["model"], "scaler_mean": fitted["scaler"].mean_.tolist(), "scaler_scale": fitted["scaler"].scale_.tolist(), "features": [FEATURE_NAMES[i] for i in columns], "params": params}, target / "extra_trees_full_data.joblib")
    write_json(target / "README.json", {
        "scores_are": "outer cross-validation, not the score of this full-data file",
        "recommended": selection["recommended"],
        "passes_predeclared_rule": selection["passes_predeclared_rule"],
        "not_a_rig_model": True,
        "raw_rar_opened": False,
    })


if __name__ == "__main__":
    main()
