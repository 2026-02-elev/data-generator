"""Non-production adapter for Extra Trees V2.

This does not edit the MLOps service. The conformal interval is not a Gaussian-process standard deviation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from features import FEATURE_NAMES, MIN_POINTS, landmark_features  # noqa: E402

V2_MODEL = Path(__file__).resolve().parents[2] / "performance_advanced_v2" / "models" / "rul" / "extra_trees_full_data.joblib"
CALIBRATION = Path(__file__).resolve().parents[1] / "models" / "rul" / "conformal_deployment.json"


class RulAdapterError(ValueError):
    pass


class RulAdapter:
    def __init__(self, model_path: Path = V2_MODEL, calibration_path: Path = CALIBRATION):
        if not Path(model_path).is_file():
            raise RulAdapterError(f"RUL model file is missing: {model_path}")
        if not Path(calibration_path).is_file():
            raise RulAdapterError(f"interval calibration is missing: {calibration_path}")
        blob = joblib.load(model_path)
        self.model = blob["model"]
        self.mean = np.asarray(blob["scaler_mean"], dtype=np.float64)
        self.scale = np.asarray(blob["scaler_scale"], dtype=np.float64)
        self.features = list(blob["features"])
        if self.features != FEATURE_NAMES:
            raise RulAdapterError("saved feature order does not match the feature code")
        self.calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        self.q = float(self.calibration["absolute_residual_q"])
        self.version = "extra_trees_v2_full_data"
        self.point_model_is_cross_validated = False

    def predict(self, cycle, capacitance_f, esr_ohm) -> dict:
        try:
            vector = landmark_features(cycle, capacitance_f, esr_ohm)
        except ValueError as exc:
            raise RulAdapterError(str(exc)) from exc
        if vector.shape != (len(FEATURE_NAMES),):
            raise RulAdapterError("feature vector has the wrong length")
        scaled = (vector.reshape(1, -1) - self.mean) / self.scale
        point = float(np.maximum(self.model.predict(scaled)[0], 0.0))
        low = max(0.0, point - self.q)
        high = point + self.q
        if not (low <= point <= high):
            raise RulAdapterError("interval bounds are not ordered around the point estimate")
        cycle = np.asarray(cycle, dtype=np.float64)
        return {
            "schema": "cellguard.rul.v2",
            "compatible_with_gpr_response": False,
            "rul_cycles": point,
            "interval_95_conformal": [low, high],
            "gpr_std": None,
            "soh_pct": round(100.0 * float(vector[0]), 6),
            "esr_ratio": round(float(vector[2]), 6),
            "current_cycle": float(cycle[-1]),
            "feature_order": self.features,
            "model_version": self.version,
            "interval_version": self.calibration["purpose"],
            "minimum_history": MIN_POINTS,
        }
