"""Ren RUL comparison. Reads cycles.csv only. Does not open raw.rar or write outside performance_advanced."""
from __future__ import annotations

import gc as garbage
import importlib.util
import json
import shutil
import sys
import tracemalloc
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
ROOT = Path(r"D:\Github repos\mlops_backend")
sys.path.insert(0, str(ROOT))


def load_rul():
    spec = importlib.util.spec_from_file_location("mlops_rul", ROOT / "app" / "pipelines" / "rul.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")


def _default(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def cell_folds(cells, seed: int, folds: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    order = sorted(cells)
    rng.shuffle(order)
    return {cid: index % folds for index, cid in enumerate(order)}


def fit_point(name: str, x_train, y_train, seed: int, config: dict):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_train)
    xs = scaler.transform(x_train)
    if name == "linear":
        model = LinearRegression()
    elif name == "ridge":
        model = Ridge(alpha=1.0)
    elif name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=int(config["tree_estimators"]), max_depth=int(config["tree_depth"]),
            min_samples_leaf=2, random_state=seed, n_jobs=1,
        )
    elif name == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=int(config["tree_estimators"]), max_depth=int(config["tree_depth"]),
            min_samples_leaf=2, random_state=seed, n_jobs=1,
        )
    elif name == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(
            max_iter=int(config["hgb_iterations"]), learning_rate=0.08, max_depth=6, random_state=seed,
        )
    else:
        raise ValueError(name)
    model.fit(xs, y_train)
    return {"scaler": scaler, "model": model}


def predict_point(fitted, x):
    return np.maximum(fitted["model"].predict(fitted["scaler"].transform(x)), 0.0)


def fit_quantile(x_train, y_train, seed: int, config: dict):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_train)
    xs = scaler.transform(x_train)
    models = {}
    for name, q in (("low", 0.025), ("mid", 0.5), ("high", 0.975)):
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=int(config["hgb_iterations"]),
            learning_rate=0.08, max_depth=6, random_state=seed,
        )
        model.fit(xs, y_train)
        models[name] = model
    return {"scaler": scaler, "models": models}


def predict_quantile(fitted, x):
    xs = fitted["scaler"].transform(x)
    mid = np.maximum(fitted["models"]["mid"].predict(xs), 0.0)
    low = fitted["models"]["low"].predict(xs)
    high = fitted["models"]["high"].predict(xs)
    return mid, np.minimum(low, high), np.maximum(low, high)


def fit_torch(kind: str, x_train, y_train, seed: int, config: dict):
    import torch

    torch.manual_seed(seed)
    x_mean, x_std = x_train.mean(0), x_train.std(0)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    y_mean, y_std = float(y_train.mean()), float(y_train.std() or 1.0)
    xs = torch.tensor((x_train - x_mean) / x_std, dtype=torch.float32)
    ys = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32).unsqueeze(1)
    width = int(config["torch_hidden"])
    if kind == "mlp":
        net = torch.nn.Sequential(torch.nn.Linear(xs.shape[1], width), torch.nn.ReLU(), torch.nn.Linear(width, 1))
    else:
        net = _residual_module()(xs.shape[1], width)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    for _ in range(int(config["torch_epochs"])):
        net.train()
        opt.zero_grad()
        loss_fn(net(xs), ys).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    return {"net": net, "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}


def _residual_module():
    import torch

    class Residual(torch.nn.Module):
        def __init__(self, n_in: int, width: int):
            super().__init__()
            self.inp = torch.nn.Linear(n_in, width)
            self.fc1 = torch.nn.Linear(width, width)
            self.fc2 = torch.nn.Linear(width, width)
            self.out = torch.nn.Linear(width, 1)

        def forward(self, x):
            h = torch.relu(self.inp(x))
            return self.out(h + torch.relu(self.fc2(torch.relu(self.fc1(h)))))

    return Residual


def predict_torch(fitted, x):
    import torch

    fitted["net"].eval()
    xs = torch.tensor((x - fitted["x_mean"]) / fitted["x_std"], dtype=torch.float32)
    with torch.no_grad():
        pred = fitted["net"](xs).numpy().ravel() * fitted["y_std"] + fitted["y_mean"]
    return np.maximum(pred, 0.0)


def split_calibration(groups, train_mask, fraction: float, seed: int):
    train_cells = sorted(set(groups[train_mask].tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(train_cells)
    cut = max(1, int(len(train_cells) * (1.0 - fraction)))
    fit_cells = set(train_cells[:cut])
    cal_cells = set(train_cells[cut:])
    return np.isin(groups, list(fit_cells)), np.isin(groups, list(cal_cells))


def score_block(pred, y, low=None, high=None, std=None):
    err = np.abs(pred - y)
    out = {"mae_cycles": float(err.mean()), "median_abs_err_cycles": float(np.median(err)), "rmse_cycles": float(np.sqrt(np.mean(err ** 2))), "n": int(len(y))}
    if std is not None:
        out["coverage_95"] = float(np.mean(err <= 1.96 * std))
        out["mean_interval_width"] = float(np.mean(3.92 * std))
    if low is not None:
        out["coverage_95"] = float(np.mean((y >= low) & (y <= high)))
        out["mean_interval_width"] = float(np.mean(high - low))
    return out


def early_rate(rul, model_predict, cells, test_cells, eols, use_cycle: bool):
    early = total = 0
    shortfalls = []
    for cid in test_cells:
        if eols[cid] is not None:
            continue
        cell = cells[cid]
        c0, r0 = rul._baseline(cell["cap"]), rul._baseline(cell["esr"])
        last = float(cell["cycle"][-1])
        for t in np.arange(rul.WINDOW, last - rul.STRIDE, 2 * rul.STRIDE):
            seen = cell["cycle"] <= t
            features = rul.features(cell["cycle"][seen], cell["cap"][seen], cell["esr"][seen], c0, r0, use_cycle)
            pred = float(model_predict(features[None, :])[0])
            total += 1
            if t + pred < last:
                early += 1
                shortfalls.append(last - (t + pred))
    return {
        "censored_early_eol_rate": (early / total) if total else None,
        "censored_points": total,
        "censored_early_shortfall_median": float(np.median(shortfalls)) if shortfalls else None,
    }


def run_point_model(rul, name, cells, fold_of, config, use_cycle=True, include_censored=True):
    x, y, groups, _ = rul._samples(cells, rul.EOL_SOH, use_cycle)
    xc, yc, groups_c, _ = rul._samples(cells, rul.EOL_SOH, use_cycle, censored=True) if include_censored else (
        np.zeros((0, x.shape[1])), np.zeros(0), np.zeros(0, dtype=object), None)
    eols = {cid: rul.eol_cycle(cells[cid]) for cid in cells}
    preds, ys, lows, highs = [], [], [], []
    early = []
    for fold, _cid in sorted({(fold, cid) for cid, fold in fold_of.items()}):
        pass
    for fold in range(int(config["rul_folds"])):
        test_cells = {cid for cid, value in fold_of.items() if value == fold}
        train = ~np.isin(groups, list(test_cells))
        test = ~train
        train_c = ~np.isin(groups_c, list(test_cells))
        fit_mask, cal_mask = split_calibration(groups, train, float(config["conformal_calibration_fraction"]), int(config["seed"]) + fold)
        x_fit = np.concatenate([x[fit_mask], xc[train_c]])
        y_fit = np.concatenate([y[fit_mask], yc[train_c]])
        if name == "hist_gradient_boosting_quantile":
            fitted = fit_quantile(x_fit, y_fit, int(config["seed"]), config)
            mid, low, high = predict_quantile(fitted, x[test])
            cal_mid, _, _ = predict_quantile(fitted, x[cal_mask])
        elif name.startswith("torch_"):
            fitted = fit_torch(name.split("_", 1)[1], x_fit, y_fit, int(config["seed"]), config)
            mid = predict_torch(fitted, x[test])
            cal_mid = predict_torch(fitted, x[cal_mask])
            low = high = None
        else:
            fitted = fit_point(name, x_fit, y_fit, int(config["seed"]), config)
            mid = predict_point(fitted, x[test])
            cal_mid = predict_point(fitted, x[cal_mask])
            low = high = None
        if low is None:
            q = float(np.quantile(np.abs(cal_mid - y[cal_mask]), 0.95)) if cal_mask.any() else 0.0
            low, high = mid - q, mid + q
        preds.append(mid); ys.append(y[test]); lows.append(low); highs.append(high)
        early.append(early_rate(rul, lambda rows, _f=fitted, _n=name: (
            predict_quantile(_f, rows)[0] if _n == "hist_gradient_boosting_quantile"
            else predict_torch(_f, rows) if _n.startswith("torch_")
            else predict_point(_f, rows)
        ), cells, test_cells, eols, use_cycle))
        del fitted
        garbage.collect()
    pred = np.concatenate(preds)
    yy = np.concatenate(ys)
    scored = score_block(pred, yy, np.concatenate(lows), np.concatenate(highs))
    points = sum(item["censored_points"] for item in early)
    fails = sum((item["censored_early_eol_rate"] or 0) * item["censored_points"] for item in early)
    scored["censored_early_eol_rate"] = (fails / points) if points else None
    scored["censored_points"] = points
    scored["interval"] = "split conformal absolute residual, or quantile HGB when named"
    return scored


def main():
    import yaml

    config = yaml.safe_load((HERE / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    out = HERE / "results" / "rul"
    before = shutil.disk_usage("D:\\")
    tracemalloc.start()
    rul = load_rul()
    cells = rul.load_ren(config["cycles_csv"])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    eols = {cid: rul.eol_cycle(cell) for cid, cell in cells.items()}
    audit = {
        "cycles_csv": config["cycles_csv"],
        "raw_rar_opened": False,
        "n_cells": len(cells),
        "n_rows": int(sum(len(cell["cycle"]) for cell in cells.values())),
        "batches": {name: sum(cid.startswith(name + "_") for cid in cells) for name in ("b1", "b2", "b3", "b4")},
        "cells_reached_eol_85": int(sum(value is not None for value in eols.values())),
        "cells_censored": int(sum(value is None for value in eols.values())),
        "matches_published_row_count": int(sum(len(cell["cycle"]) for cell in cells.values())) == 1129887,
        "matches_published_cell_count": len(cells) == 113,
        "load_tracemalloc_peak_bytes": int(peak),
        "disk_free_before_bytes": before.free,
        "disk_total_bytes": before.total,
        "disk_free_fraction": before.free / before.total,
    }
    write_json(out / "audit.json", audit)
    print("audit", json.dumps({k: audit[k] for k in ("n_cells", "n_rows", "cells_reached_eol_85", "cells_censored")}), flush=True)
    if not audit["matches_published_row_count"] or not audit["matches_published_cell_count"]:
        raise SystemExit("cycles.csv does not match the published Ren table; stopping before training")

    def load_or_run(path: Path, label: str, fn):
        if path.exists():
            print(f"reuse {label}", flush=True)
            return json.loads(path.read_text(encoding="utf-8"))
        print(label, flush=True)
        result = fn()
        write_json(path, result)
        return result

    gpr_cell = load_or_run(out / "gpr_cell.json", "gpr cell final", lambda: rul.evaluate_cv(cells, use_cycle=True, include_censored=True, seed=int(config["seed"])))
    print("gpr", gpr_cell["gpr"], "early", gpr_cell["censored_early_eol_rate"], flush=True)
    gpr_obs = load_or_run(out / "gpr_cell_observed_only.json", "gpr cell without censored labels", lambda: rul.evaluate_cv(cells, use_cycle=True, include_censored=False, seed=int(config["seed"])))
    print("gpr observed", gpr_obs["gpr"]["mae_cycles"], "early", gpr_obs["censored_early_eol_rate"], flush=True)
    gpr_batch = load_or_run(out / "gpr_batch.json", "gpr leave one batch out", lambda: rul.evaluate_cv(cells, use_cycle=True, include_censored=True, seed=int(config["seed"]), group_of=lambda cid: cid.split("_")[0]))
    print("gpr batch", gpr_batch["gpr"]["mae_cycles"], flush=True)

    folds = cell_folds(cells, int(config["seed"]), int(config["rul_folds"]))
    challengers = {}
    for name in ("linear", "ridge", "random_forest", "extra_trees", "hist_gradient_boosting", "hist_gradient_boosting_quantile", "torch_mlp", "torch_residual"):
        print("fit", name, flush=True)
        try:
            challengers[name] = run_point_model(rul, name, cells, folds, config)
            write_json(out / "challengers.json", challengers)
            print(name, challengers[name]["mae_cycles"], challengers[name]["censored_early_eol_rate"], flush=True)
        except Exception as exc:
            challengers[name] = {"error": f"{type(exc).__name__}: {exc}"}
            write_json(out / "challengers.json", challengers)
            print("FAILED", name, exc, flush=True)
        garbage.collect()

    original_cap = rul.PSEUDO_EOL_CAP
    sensitivity = {}
    for cap in config["pseudo_caps_for_sensitivity"]:
        if int(cap) == original_cap:
            sensitivity[str(cap)] = {"mae_cycles": gpr_cell["gpr"]["mae_cycles"], "early": gpr_cell["censored_early_eol_rate"], "source": "main gpr run"}
            continue
        print("cap", cap, flush=True)
        rul.PSEUDO_EOL_CAP = int(cap)
        result = rul.evaluate_cv(cells, use_cycle=True, include_censored=True, seed=int(config["seed"]))
        sensitivity[str(cap)] = {"mae_cycles": result["gpr"]["mae_cycles"], "coverage_95": result["gpr"].get("coverage_95"), "early": result["censored_early_eol_rate"]}
    rul.PSEUDO_EOL_CAP = original_cap
    write_json(out / "pseudo_cap_sensitivity.json", sensitivity)

    gpr_mae = float(gpr_cell["gpr"]["mae_cycles"])
    gpr_batch_mae = float(gpr_batch["gpr"]["mae_cycles"])
    gpr_early = float(gpr_cell["censored_early_eol_rate"])
    ranked = []
    for name, row in challengers.items():
        if "mae_cycles" not in row:
            continue
        batch = None
        if row["mae_cycles"] < gpr_mae:
            print("batch check", name, flush=True)
            batch = batch_mae_for(rul, name, cells, config)
            row["batch_mae_cycles"] = batch
        ranked.append((name, row))
    write_json(out / "challengers.json", challengers)
    r1 = min(ranked, key=lambda item: item[1]["mae_cycles"])[0] if ranked else "gpr"
    if r1 != "gpr" and challengers[r1]["mae_cycles"] > gpr_mae:
        r1 = "gpr"
    if ranked and min(item[1]["mae_cycles"] for item in ranked) > gpr_mae:
        r1 = "gpr"
    reliable = [item for item in ranked if (item[1].get("coverage_95") or 0) >= 0.90 and (item[1].get("censored_early_eol_rate") or 1) <= 0.05]
    r2 = min(reliable, key=lambda item: item[1]["mae_cycles"])[0] if reliable else "gpr"
    adopted = "gpr"
    reason = "No challenger beat the reproduced GPR on the predeclared cell, batch, and censored-cell rule."
    passers = []
    for name, row in ranked:
        batch = row.get("batch_mae_cycles")
        if batch is None:
            continue
        if row["mae_cycles"] < gpr_mae and batch <= gpr_batch_mae * 1.10 and (row.get("censored_early_eol_rate") or 1) <= gpr_early + 0.01:
            passers.append((name, row))
    if passers:
        adopted = min(passers, key=lambda item: item[1]["mae_cycles"])[0]
        reason = "The adopted model is the passer with the lowest cell MAE under the predeclared cell, batch, and censored-cell rule. Coverage is reported separately and is not part of this gate."
    selection = {
        "reproduced_gpr_cell_mae": gpr_mae,
        "reproduced_gpr_batch_mae": gpr_batch_mae,
        "reproduced_gpr_coverage_95": gpr_cell["gpr"].get("coverage_95"),
        "reproduced_gpr_early_eol_rate": gpr_early,
        "r1_lowest_observed_mae": r1,
        "r2_reliable": r2,
        "r3_adopted": adopted,
        "reason": reason,
        "published_numbers_not_recomputed_here": {"cell_mae": 650, "batch_mae": 1022, "coverage_95": 0.949, "early_rate": 0.026},
    }
    write_json(out / "selection.json", selection)
    after = shutil.disk_usage("D:\\")
    write_json(out / "disk.json", {"free_before": before.free, "free_after": after.free, "delta_bytes": before.free - after.free})
    print("selection", json.dumps(selection), flush=True)
    print("done", flush=True)


def batch_mae_for(rul, name, cells, config):
    batches = sorted({cid.split("_")[0] for cid in cells})
    x, y, groups, _ = rul._samples(cells, rul.EOL_SOH, True)
    xc, yc, groups_c, _ = rul._samples(cells, rul.EOL_SOH, True, censored=True)
    preds, ys = [], []
    for batch in batches:
        test = np.array([cid.split("_")[0] == batch for cid in groups])
        test_c = np.array([cid.split("_")[0] == batch for cid in groups_c])
        if name == "hist_gradient_boosting_quantile":
            fitted = fit_quantile(np.concatenate([x[~test], xc[~test_c]]), np.concatenate([y[~test], yc[~test_c]]), int(config["seed"]), config)
            pred = predict_quantile(fitted, x[test])[0]
        elif name.startswith("torch_"):
            fitted = fit_torch(name.split("_", 1)[1], np.concatenate([x[~test], xc[~test_c]]), np.concatenate([y[~test], yc[~test_c]]), int(config["seed"]), config)
            pred = predict_torch(fitted, x[test])
        else:
            fitted = fit_point(name, np.concatenate([x[~test], xc[~test_c]]), np.concatenate([y[~test], yc[~test_c]]), int(config["seed"]), config)
            pred = predict_point(fitted, x[test])
        preds.append(pred); ys.append(y[test])
        del fitted
        garbage.collect()
    return float(np.mean(np.abs(np.concatenate(preds) - np.concatenate(ys))))


if __name__ == "__main__":
    main()
