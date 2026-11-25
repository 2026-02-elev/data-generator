"""Retrain the validation-best models and store them. They are not adopted."""
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_v2 import (  # noqa: E402
    EIGHT,
    SINGLE,
    collect,
    fit_trees,
    stack,
    stream_episodes,
)
from sklearn.preprocessing import StandardScaler

episodes, _extra = stream_episodes(sys.argv[1])
packed = collect(episodes, 20)
x, y = stack(packed, "train", 12, None)
scaler = StandardScaler().fit(x)
model = fit_trees("lightgbm", scaler.transform(x), y)
dest = ROOT / "models" / "experiment_b"
dest.mkdir(parents=True, exist_ok=True)
joblib.dump(model, dest / "model.joblib")
joblib.dump(scaler, dest / "preprocessing.joblib")
xs, ys = stack({eid: item for eid, item in packed.items() if item["y"] in SINGLE}, "train", 12, SINGLE)
scaler_a = StandardScaler().fit(xs)
model_a = fit_trees("hist_gradient_boosting", scaler_a.transform(xs), ys)
dest_a = ROOT / "models" / "experiment_a"
dest_a.mkdir(parents=True, exist_ok=True)
joblib.dump(model_a, dest_a / "model.joblib")
joblib.dump(scaler_a, dest_a / "preprocessing.joblib")
manifest = {
    "adopted": False,
    "reason": "validation and test normal episodes all produced a fault call",
    "window_s": 20,
    "persistence": 3,
    "experiment_b": "lightgbm",
    "experiment_a": "hist_gradient_boosting",
    "dataset_sha256": "bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073",
    "reproduction": "PARTIAL_REPRODUCTION",
    "commanded_injection_limit": "Labels are commanded fault combinations, not independently verified natural faults.",
}
(dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
(dest_a / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("saved", type(model_a).__name__, type(model).__name__)
