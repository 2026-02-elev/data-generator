"""Validation-only pack aggregation of per-cell scores. No test scoring.

A cell is positive only when an onset names that cell. The pack label is not
copied onto the other cells.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.gapfill import (  # noqa: E402
    EXPECTED_SHA,
    build_windows,
    cell_encoding,
    cell_index,
    plain,
)
from common.dataset import stream_episodes  # noqa: E402
from run_v2 import EIGHT, FAULTS, SEED, class_from_bits, metrics  # noqa: E402


def cell_bits(episode: dict, t_end: float, encoding: str):
    bits = np.zeros((4, 3), dtype=np.int8)
    if not episode["onsets"]:
        return bits if episode["y"] == "NONE" else None
    for event in episode["onsets"]:
        if event["t"] > t_end + 0.5:
            continue
        index = cell_index(event.get("cell"), encoding)
        if index is None:
            return None
        bits[index, FAULTS.index(event["fault"])] = 1
    return bits


def sticky(proba, threshold, persistence):
    fired = np.zeros(3, dtype=int)
    run = np.zeros(3, dtype=int)
    for row in proba >= threshold:
        run = np.where(row, run + 1, 0)
        fired = np.where(run >= persistence, 1, fired)
    return class_from_bits(fired)


def main():
    episodes, extra = stream_episodes(sys.argv[1])
    if extra["audit"]["sha256"] != EXPECTED_SHA:
        raise SystemExit("dataset sha256 mismatch")
    for episode in episodes.values():
        if episode["t"]:
            episode["z"] = np.full((len(episode["t"]), 4), np.nan)
    sensor, _partial, _residual, _expanded = build_windows(episodes)
    encoding = cell_encoding(episodes)
    train_x, train_y = [], []
    usable = 0
    skipped = 0
    for eid, item in sensor.items():
        episode = episodes[eid]
        if item["split"] != "train":
            continue
        kept_x, kept_y = [], []
        for row, stamp, known in zip(item["x"], item["t"], item["known"]):
            if not known:
                continue
            bits = cell_bits(episode, float(stamp), encoding)
            if bits is None:
                skipped += 1
                kept_x = []
                break
            for cell in range(4):
                kept_x.append(row[8 * cell:8 * cell + 8])
                kept_y.append(bits[cell])
        if not kept_x:
            continue
        usable += 1
        if len(kept_x) > 12 * 4:
            index = np.linspace(0, len(kept_x) - 1, 12 * 4).astype(int)
            kept_x = [kept_x[i] for i in index]
            kept_y = [kept_y[i] for i in index]
        train_x.extend(kept_x)
        train_y.extend(kept_y)
    features = np.vstack(train_x)
    labels = np.vstack(train_y)
    scaler = StandardScaler().fit(features)
    models = []
    for column in range(3):
        model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=SEED)
        model.fit(scaler.transform(features), labels[:, column])
        models.append(model)

    def probabilities(window):
        columns = []
        for model in models:
            cells = scaler.transform(np.vstack([window[8 * cell:8 * cell + 8] for cell in range(4)]))
            proba = model.predict_proba(cells)
            classes = list(model.classes_)
            columns.append(proba[:, classes.index(1)] if 1 in classes else np.zeros(4))
        return np.column_stack(columns)

    scores = {}
    for name, reduce in (
        ("max", lambda p: p.max(axis=0)),
        ("mean", lambda p: p.mean(axis=0)),
        ("noisy_or", lambda p: 1.0 - np.prod(1.0 - p, axis=0)),
    ):
        truth, pred = [], []
        for eid, item in sensor.items():
            if item["split"] != "val":
                continue
            series = [reduce(probabilities(row)) for row in item["x"]]
            truth.append(item["y"])
            pred.append(sticky(np.vstack(series), 0.5, 3))
        table = metrics(truth, pred, EIGHT)
        scores[name] = {
            "macro_f1": table["macro_f1"],
            "accuracy": table["accuracy"],
            "none_false_alarms": table["none_false_alarms"],
            "none_support": table["none_support"],
            "n": table["n"],
            "test_scored": False,
        }
    payload = {
        "cell_encoding": encoding,
        "train_episodes_with_cell_labels": usable,
        "train_windows_skipped_for_missing_cell": skipped,
        "validation": scores,
        "pack_label_copied_to_every_cell": False,
    }
    summary_path = ROOT / "results" / "gapfill_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["cell_aggregation_validation"] = payload
    summary_path.write_text(json.dumps(plain(summary), indent=2), encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()