"""Score one Ren-style feature row with the saved Extra Trees model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soh", type=float, required=True)
    parser.add_argument("--soh-slope", type=float, required=True)
    parser.add_argument("--esr-ratio", type=float, required=True)
    parser.add_argument("--esr-slope", type=float, required=True)
    parser.add_argument("--cycle-k", type=float, required=True)
    args = parser.parse_args()
    blob = joblib.load(ROOT / "models" / "rul" / "extra_trees.joblib")
    raw = np.array([[args.soh, args.soh_slope, args.esr_ratio, args.esr_slope, args.cycle_k]], dtype=np.float64)
    scaled = (raw - np.asarray(blob["scaler_mean"])) / np.asarray(blob["scaler_scale"])
    pred = float(max(blob["model"].predict(scaled)[0], 0.0))
    print(json.dumps({"rul_cycles": pred, "dataset": "Ren feature row, not a CellGuard rig measurement"}))


if __name__ == "__main__":
    main()
