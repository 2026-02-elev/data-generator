"""Score one Ren landmark with the full-data Extra Trees file.

The printed number is not a cross-validated score and is not a rig RUL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="Comma-separated values in the saved feature order")
    args = parser.parse_args()
    blob = joblib.load(ROOT / "models" / "rul" / "extra_trees_full_data.joblib")
    values = np.asarray([float(part) for part in args.features.split(",")], dtype=np.float64)
    if values.shape != (len(blob["features"]),):
        raise SystemExit(f"expected {len(blob['features'])} features: {blob['features']}")
    scaled = (values - np.asarray(blob["scaler_mean"])) / np.asarray(blob["scaler_scale"])
    pred = float(max(blob["model"].predict(scaled.reshape(1, -1))[0], 0.0))
    print(json.dumps({"rul_cycles": pred, "dataset": "Ren landmark, not a CellGuard rig measurement", "features": blob["features"]}))


if __name__ == "__main__":
    main()
