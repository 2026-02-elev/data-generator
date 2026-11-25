"""Fit the loadable Extra Trees file when it is missing.

The four reports are maintained under reports/ from the saved JSON.
This script does not retrain GPR or the challengers and does not overwrite those reports.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parents[2]
RUL_RUN = HERE / "src" / "rul_models" / "run_rul.py"


def save_extra_trees():
    model_path = HERE / "models" / "rul" / "extra_trees.joblib"
    if model_path.exists():
        print("model exists", model_path)
        return
    spec = importlib.util.spec_from_file_location("rul_run", RUL_RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    audit = json.loads((HERE / "results" / "rul" / "audit.json").read_text(encoding="utf-8"))
    config = {"tree_estimators": 80, "tree_depth": 12, "seed": 0, "cycles_csv": audit["cycles_csv"]}
    rul = module.load_rul()
    cells = rul.load_ren(config["cycles_csv"])
    x, y, _, _ = rul._samples(cells, rul.EOL_SOH, True, censored=False)
    xc, yc, _, _ = rul._samples(cells, rul.EOL_SOH, True, censored=True)
    fitted = module.fit_point("extra_trees", np.concatenate([x, xc]), np.concatenate([y, yc]), 0, config)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": fitted["model"],
        "scaler_mean": fitted["scaler"].mean_.tolist(),
        "scaler_scale": fitted["scaler"].scale_.tolist(),
        "features": ["soh", "soh_slope", "esr_ratio", "esr_slope", "cycle_k"],
    }, model_path)
    (model_path.parent / "README.json").write_text(json.dumps({
        "scores_are": "cell-level and batch-level cross-validation, not the score of this full-data file",
        "fit": "all Ren cells after cross-validation, including censored cells with the published log-cycle pseudo EOL",
        "not_a_rig_model": True,
    }, indent=2), encoding="utf-8")


def main():
    save_extra_trees()
    after = shutil.disk_usage("D:\\")
    (HERE / "results" / "disk_after_reports.json").write_text(
        json.dumps({"free_after": after.free, "free_fraction": after.free / after.total}),
        encoding="utf-8",
    )
    print("reports", HERE / "reports")


if __name__ == "__main__":
    main()
