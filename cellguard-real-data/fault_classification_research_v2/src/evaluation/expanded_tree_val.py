"""Validation-only LightGBM on the expanded window. No test scoring."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common.dataset import stream_episodes  # noqa: E402
from evaluation.gapfill import EXPECTED_SHA, build_windows, plain  # noqa: E402
from run_v2 import EIGHT, SEED, episode_calls, fit_trees, metrics, stack  # noqa: E402


def main():
    episodes, extra = stream_episodes(sys.argv[1])
    if extra["audit"]["sha256"] != EXPECTED_SHA:
        raise SystemExit("dataset sha256 mismatch")
    for episode in episodes.values():
        if episode["t"]:
            episode["z"] = np.full((len(episode["t"]), 4), np.nan)
    _sensor, _partial, _residual, expanded = build_windows(episodes)
    features, labels = stack(expanded, "train", 12, None)
    scaler = StandardScaler().fit(features)
    model = fit_trees("lightgbm", scaler.transform(features), labels, seed=SEED)
    validation = {key: value for key, value in expanded.items() if value["split"] == "val"}
    _ids, truth, pred = episode_calls(validation, model, scaler, EIGHT, 3)
    table = metrics(truth, pred, EIGHT)
    summary_path = ROOT / "results" / "gapfill_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["controls_validation"]["expanded_lightgbm_persistence_3"] = table
    summary["controls_validation"]["expanded_lightgbm_persistence_3"]["test_scored"] = False
    summary_path.write_text(json.dumps(plain(summary), indent=2), encoding="utf-8")
    print("expanded lightgbm val", round(table["macro_f1"], 4), "FA", table["none_false_alarms"], "/", table["none_support"])


if __name__ == "__main__":
    main()
