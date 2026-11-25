"""Non-production adapter for the published ridge voltage model.

Voltage MAE and fault onset are different measurements. The adopted detector is persistence residual plus temperature rise.
The simplified EWMA detector from the V1 study had zero onset recall and is not this detector.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RIDGE = Path(__file__).resolve().parents[3] / "results" / "phase6" / "model_package" / "ridge_numpy.npz"
FEATURE_NAMES = [
    "v1", "v2", "v3", "v4",
    "t1", "t2", "t3", "t4",
    "spread",
    "dv1", "dv2", "dv3", "dv4",
    "dt_prev",
]
CELL_ORDER = ["cell_1", "cell_2", "cell_3", "cell_4"]


class ResidualAdapterError(ValueError):
    pass


class EwmaState:
    def __init__(self, alpha: float = 0.2, max_gap_s: float = 2.5):
        self.alpha = alpha
        self.max_gap_s = max_gap_s
        self.value = None
        self.run_id = None

    def update(self, residual, dt_s: float, run_id: str):
        residual = np.asarray(residual, dtype=np.float64)
        reset = self.value is None or run_id != self.run_id or dt_s > self.max_gap_s
        self.run_id = run_id
        if reset:
            self.value = residual.copy()
        else:
            self.value = self.alpha * residual + (1.0 - self.alpha) * self.value
        return self.value.copy()


class ResidualAdapter:
    def __init__(self, path: Path = RIDGE):
        if not Path(path).is_file():
            raise ResidualAdapterError(f"ridge file is missing: {path}")
        blob = np.load(path)
        self.coef = np.asarray(blob["coef"], dtype=np.float64)
        self.intercept = np.asarray(blob["intercept"], dtype=np.float64)
        self.mean = np.asarray(blob["mean"], dtype=np.float64)
        self.std = np.asarray(blob["std"], dtype=np.float64)
        self.median = np.asarray(blob["median"], dtype=np.float64)
        if self.coef.shape != (4, 14):
            raise ResidualAdapterError("ridge coefficients are not 4 outputs by 14 inputs")
        self.version = "ridge_alpha_0.1"
        self.adopted_detector = "persistence_residual_plus_temperature_rise"

    def predict_voltage(self, features) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.shape[1] != 14:
            raise ResidualAdapterError("ridge input must have 14 columns")
        if not np.isfinite(features).all():
            raise ResidualAdapterError("ridge input contains NaN or Inf")
        filled = np.where(np.isfinite(features), features, self.median)
        scaled = (filled - self.mean) / self.std
        return scaled @ self.coef.T + self.intercept

    def residual(self, features, observed_voltage) -> np.ndarray:
        observed = np.asarray(observed_voltage, dtype=np.float64)
        predicted = self.predict_voltage(features)
        if observed.shape != predicted.shape:
            raise ResidualAdapterError("observed voltage shape does not match the four cell outputs")
        return observed - predicted
