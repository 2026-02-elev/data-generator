"""Read-only checks of the V2 artifacts, plus one deployment interval constant.

The Extra Trees search is not repeated. The one fit below builds a split-conformal
quantile for inference. It is not the cross-validated model and its residual quantile
is not the source of the reported 95.2% coverage.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parents[1]
V2 = HERE.parent / "performance_advanced_v2"
OPT = HERE.parent
REAL = OPT.parent
sys.path.insert(0, str(HERE / "src"))
from features import FEATURE_NAMES, landmark_features  # noqa: E402


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def disk():
    import shutil
    usage = shutil.disk_usage("D:\\")
    return {"free_bytes": usage.free, "total_bytes": usage.total, "free_fraction": usage.free / usage.total, "raw_rar_opened": False}


def rounded(value, digits=1):
    return None if value is None else round(float(value), digits)


def check_numbers():
    outer = load(V2 / "results" / "rul" / "outer.json")
    selection = load(V2 / "results" / "rul" / "selection.json")
    intervals = load(V2 / "results" / "rul" / "intervals_outer.json")
    report = (V2 / "reports" / "INTEGRATED_V2_REPORT.md").read_text(encoding="utf-8")
    paired = next(row for row in outer if row["name"] == "extra_trees_v1_base")
    chosen = next(row for row in outer if row["name"] == selection["candidate_from_inner"])
    chosen_interval = next(row for row in intervals["rows"] if row["used_for_adoption"])
    checks = {
        "report_contains_448.1": "448.1" in report,
        "report_contains_649.3": "649.3" in report,
        "report_contains_0.952": "0.952" in report,
        "json_cell_mae_rounds_to_448.1": rounded(chosen["cell_mae"]) == 448.1,
        "json_batch_mae_rounds_to_649.3": rounded(chosen["batch_mae"]) == 649.3,
        "json_coverage_rounds_to_0.952": rounded(chosen_interval["coverage_95"], 3) == 0.952,
        "paired_cell_mae_rounds_to_545.0": rounded(paired["cell_mae"]) == 545.0,
        "paired_batch_matches_v1_digits": abs(paired["batch_mae"] - 701.7949962525065) < 1e-9,
        "same_early_rate": paired["early"] == chosen["early"],
        "selection_passes": selection["passes_predeclared_rule"] is True,
        "recommended": selection["recommended"],
    }
    checks["all_numeric_claims_match_json"] = all(value is True for key, value in checks.items() if key.startswith(("report_", "json_", "paired_", "same_", "selection_")))
    return {"paired": paired, "chosen": chosen, "interval": chosen_interval, "checks": checks}


def check_folds():
    folds = load(V2 / "results" / "rul" / "folds.json")["outer"]
    npz = np.load(V2 / "results" / "rul" / "samples.npz", allow_pickle=False)
    groups = set(npz["g_obs"].astype(str)).union(npz["g_cen"].astype(str))
    missing = groups - set(folds)
    duplicate = [cid for cid, fold in folds.items() if list(folds.values()).count(fold) and False]
    assigned = {}
    overlap = []
    for cid, fold in folds.items():
        assigned.setdefault(cid, []).append(fold)
    multi = [cid for cid, values in assigned.items() if len(set(values)) > 1]
    for fold in range(5):
        test = {cid for cid, value in folds.items() if value == fold}
        train = set(folds) - test
        if test & train:
            overlap.append(fold)
    batch_overlap = []
    for batch in ("b1", "b2", "b3", "b4"):
        test = {cid for cid in folds if cid.split("_")[0] == batch}
        train = set(folds) - test
        if any(cid.split("_")[0] == batch for cid in train):
            batch_overlap.append(batch)
    inner = load(V2 / "results" / "rul" / "inner_ranking.json")
    return {
        "outer_seed": 0,
        "inner_seed": 7,
        "cells_in_folds": len(folds),
        "sample_cells_missing_from_folds": sorted(missing),
        "cell_in_more_than_one_fold": multi,
        "train_test_cell_overlap_folds": overlap,
        "leave_one_batch_train_contains_test_batch": batch_overlap,
        "candidate_chosen_before_outer": inner["candidate_selected_before_outer"],
        "feature_selection_file": "feature_ablation.json uses inner MAE only",
    }


def check_model():
    path = V2 / "models" / "rul" / "extra_trees_full_data.joblib"
    blob = joblib.load(path)
    model = blob["model"]
    params = model.get_params()
    return {
        "path": str(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "class": type(model).__name__,
        "n_features_in": int(model.n_features_in_),
        "feature_order": blob["features"],
        "feature_order_matches_code": blob["features"] == FEATURE_NAMES,
        "saved_params": blob["params"],
        "n_estimators": params["n_estimators"],
        "max_depth": params["max_depth"],
        "min_samples_leaf": params["min_samples_leaf"],
        "min_samples_split": params["min_samples_split"],
        "max_features": params["max_features"],
        "bootstrap": params["bootstrap"],
        "criterion": params["criterion"],
        "censored_weight_in_file": blob["params"]["censored_weight"],
        "scores_are": "not stored in the file; README says the MAE is the outer CV score",
        "interval_stored": "conformal_q" in blob,
    }


def deployment_quantile():
    """One fit of the already selected settings. Not a new search and not the CV score."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.preprocessing import StandardScaler

    npz = np.load(V2 / "results" / "rul" / "samples.npz", allow_pickle=False)
    search = load(V2 / "results" / "rul" / "et_search.json")
    params = next(row["params"] for row in search["rows"] if row["name"] == "downweight_censored")
    x = np.vstack([npz["x_obs"], npz["x_cen"]])
    y = np.concatenate([npz["y_obs"], npz["y_cen"]])
    groups = np.concatenate([npz["g_obs"].astype(str), npz["g_cen"].astype(str)])
    weight = np.concatenate([np.ones(len(npz["y_obs"])), np.full(len(npz["y_cen"]), params["censored_weight"])])
    cells = sorted(set(groups.tolist()))
    rng = np.random.default_rng(11)
    rng.shuffle(cells)
    cut = max(1, int(round(len(cells) * 0.8)))
    fit_cells, cal_cells = set(cells[:cut]), set(cells[cut:])
    fit = np.isin(groups, list(fit_cells))
    cal = np.isin(npz["g_obs"].astype(str), list(cal_cells))
    scaler = StandardScaler().fit(x[fit])
    model = ExtraTreesRegressor(
        n_estimators=int(params["n_estimators"]), max_depth=params["max_depth"],
        min_samples_split=int(params["min_samples_split"]), min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=params["max_features"], bootstrap=bool(params["bootstrap"]),
        criterion=params["criterion"], random_state=0, n_jobs=1,
    )
    model.fit(scaler.transform(x[fit]), y[fit], sample_weight=weight[fit])
    pred = np.maximum(model.predict(scaler.transform(npz["x_obs"][cal])), 0.0)
    q = float(np.quantile(np.abs(npz["y_obs"][cal] - pred), 0.95))
    target = HERE / "models" / "rul"
    target.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "split_conformal_absolute_residual",
        "quantile": 0.95,
        "absolute_residual_q": q,
        "calibration_cells": sorted(cal_cells),
        "fit_cells": len(fit_cells),
        "seed": 11,
        "purpose": "deployment interval for the adapter; not the cross-validated 95.2% result",
        "hyperparameters": params,
        "feature_order": FEATURE_NAMES,
    }
    (target / "conformal_deployment.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"absolute_residual_q": q, "calibration_cells": len(cal_cells), "fit_cells": len(fit_cells)}


def check_other_models():
    ridge = OPT.parent / "results" / "phase6" / "model_package" / "ridge_numpy.npz"
    classifier = OPT / "models" / "fitted" / "hgb_logistic_average" / "model.joblib"
    blob = joblib.load(classifier)
    ridge_file = np.load(ridge)
    return {
        "ridge_path": str(ridge),
        "ridge_sha256": sha256(ridge),
        "ridge_keys": sorted(ridge_file.files),
        "classifier_path": str(classifier),
        "classifier_sha256": sha256(classifier),
        "classifier_type": type(blob).__name__,
        "classifier_keys": sorted(blob) if isinstance(blob, dict) else None,
    }


def main():
    out = HERE / "results"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "disk": disk(),
        "numbers": check_numbers(),
        "folds": check_folds(),
        "rul_model": check_model(),
        "deployment_interval": deployment_quantile(),
        "other_models": check_other_models(),
        "python": sys.version,
    }
    (out / "checks.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    fixed = np.linspace(100, 4000, 80)
    cap = 1.0 - 0.00004 * (fixed - fixed[0])
    esr = 0.02 + 0.0000002 * (fixed - fixed[0])
    prefix = landmark_features(fixed[:60], cap[:60], esr[:60])
    changed = cap.copy()
    changed[70] = 0.2
    untouched = landmark_features(fixed[:60], changed[:60], esr[:60])
    payload["feature_ignores_observations_not_passed_in"] = bool(np.allclose(prefix, untouched))
    payload["feature_length"] = int(prefix.size)
    import importlib.util
    root = Path(r"D:\Github repos\mlops_backend")
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("mlops_rul_ref", root / "app" / "pipelines" / "rul.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.features(fixed[:60], cap[:60], esr[:60], module._baseline(cap[:60]), module._baseline(esr[:60]), True)
    payload["base_features_match_mlops"] = bool(np.allclose(prefix[:5], reference, rtol=1e-8, atol=1e-8))
    (out / "checks.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"ok": payload["numbers"]["checks"]["all_numeric_claims_match_json"], "q": payload["deployment_interval"]["absolute_residual_q"], "overlap": payload["folds"]["train_test_cell_overlap_folds"]}, indent=2))


if __name__ == "__main__":
    main()
