"""Non-production adapter for the saved HGB + logistic average.

The edge MLP uses 17 features per cell. This model uses 44 pack-window features and is not that network.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "models" / "fitted" / "hgb_logistic_average" / "model.joblib"
MANIFEST = Path(__file__).resolve().parents[2] / "models" / "fitted" / "hgb_logistic_average" / "manifest.json"
CLASSES = ["NORMAL", "ESR", "LEAK", "HEAT"]


class ClassifierAdapterError(ValueError):
    pass


def _align(proba: np.ndarray, model_classes) -> np.ndarray:
    index = [list(model_classes).index(name) for name in CLASSES]
    return np.asarray(proba, dtype=np.float64)[:, index]


class ClassifierAdapter:
    def __init__(self, model_path: Path = MODEL, manifest_path: Path = MANIFEST):
        if not Path(model_path).is_file() or not Path(manifest_path).is_file():
            raise ClassifierAdapterError("classifier model or manifest is missing")
        blob = joblib.load(model_path)
        self.hgb = blob["model"]["hgb"]
        self.logistic = blob["model"]["logistic"]
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.names = list(manifest["feature_names"])
        self.median = np.asarray(manifest["scaler_median"], dtype=np.float64)
        self.mean = np.asarray(manifest["scaler_mean"], dtype=np.float64)
        self.std = np.asarray(manifest["scaler_std"], dtype=np.float64)
        if not (len(self.names) == len(self.mean) == self.hgb.n_features_in_ == 44):
            raise ClassifierAdapterError("classifier feature count is not 44")
        self.version = "hgb_logistic_average"

    def _scale(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != 44:
            raise ClassifierAdapterError("classifier input must have shape (n, 44)")
        if not np.isfinite(features).all():
            raise ClassifierAdapterError("classifier input contains NaN or Inf")
        return (features - self.mean) / self.std

    def predict(self, features) -> dict:
        scaled = self._scale(np.asarray(features, dtype=np.float64))
        hgb = _align(self.hgb.predict_proba(scaled), self.hgb.classes_)
        logistic = _align(self.logistic.predict_proba(scaled), self.logistic.classes_)
        mixed = 0.5 * (hgb + logistic)
        labels = [CLASSES[int(i)] for i in np.argmax(mixed, axis=1)]
        return {
            "schema": "cellguard.classifier.pack44",
            "compatible_with_edge_mlp": False,
            "classes": CLASSES,
            "probabilities": mixed.tolist(),
            "label": labels,
            "model_version": self.version,
            "single_label": True,
        }
