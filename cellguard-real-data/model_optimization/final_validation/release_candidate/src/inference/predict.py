"""Inference for the adopted files. Large model files stay at their original paths."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPT = ROOT.parents[1]
REAL = ROOT.parents[2]
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))

from features import FEATURE_NAMES, landmark_features  # noqa: E402

RUL_MODEL = OPT / "performance_advanced_v2" / "models" / "rul" / "extra_trees_full_data.joblib"
RUL_INTERVAL = ROOT / "models" / "rul" / "conformal_deployment.json"
CLASSIFIER = OPT / "models" / "fitted" / "hgb_logistic_average" / "model.joblib"
CLASSIFIER_MANIFEST = CLASSIFIER.with_name("manifest.json")
RIDGE = REAL / "results" / "phase6" / "model_package" / "ridge_numpy.npz"
CLASSES = ["NORMAL", "ESR", "LEAK", "HEAT"]


def predict_rul(cycle, capacitance_f, esr_ohm) -> dict:
    blob = joblib.load(RUL_MODEL)
    if list(blob["features"]) != FEATURE_NAMES:
        raise ValueError("feature order mismatch")
    calibration = json.loads(RUL_INTERVAL.read_text(encoding="utf-8"))
    vector = landmark_features(cycle, capacitance_f, esr_ohm)
    mean = np.asarray(blob["scaler_mean"], dtype=np.float64)
    scale = np.asarray(blob["scaler_scale"], dtype=np.float64)
    scaled = ((vector - mean) / scale).reshape(1, -1)
    point = float(np.maximum(blob["model"].predict(scaled)[0], 0.0))
    q = float(calibration["absolute_residual_q"])
    return {
        "schema": "cellguard.rul.v2",
        "rul_cycles": point,
        "interval_95_conformal": [max(0.0, point - q), point + q],
        "gpr_std": None,
        "interval_is_cross_validated_coverage": False,
    }


def predict_fault(features) -> dict:
    blob = joblib.load(CLASSIFIER)
    manifest = json.loads(CLASSIFIER_MANIFEST.read_text(encoding="utf-8"))
    values = np.asarray(features, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] != 44 or not np.isfinite(values).all():
        raise ValueError("fault input must be finite and have 44 columns")
    scaled = (values - np.asarray(manifest["scaler_mean"])) / np.asarray(manifest["scaler_std"])
    models = blob["model"]

    def align(proba, classes):
        return proba[:, [list(classes).index(name) for name in CLASSES]]

    mixed = 0.5 * (
        align(models["hgb"].predict_proba(scaled), models["hgb"].classes_)
        + align(models["logistic"].predict_proba(scaled), models["logistic"].classes_)
    )
    return {"classes": CLASSES, "probabilities": mixed.tolist(), "label": CLASSES[int(np.argmax(mixed[0]))]}


def predict_voltage(features) -> np.ndarray:
    blob = np.load(RIDGE)
    values = np.asarray(features, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] != 14 or not np.isfinite(values).all():
        raise ValueError("voltage input must be finite and have 14 columns")
    scaled = (values - blob["mean"]) / blob["std"]
    return scaled @ blob["coef"].T + blob["intercept"]
