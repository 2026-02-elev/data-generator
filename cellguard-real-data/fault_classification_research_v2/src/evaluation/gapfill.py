"""Required controls that the first V2 run did not execute.

Validation chooses every new comparison. The official test split is scored once,
for the multilabel head only. Onset horizons, protocol features, aggregation,
and decision-rule variants stay on validation. Nothing here is adopted.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss, jaccard_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from baseline_reproduction.partial_features import (  # noqa: E402
    EXCLUDED_TEAM_FEATURES,
    fit_train_baseline_residual,
    sensor_partial,
    z_stats,
)
from causal_features.windows import NAMES, window_vector  # noqa: E402
from common.dataset import stream_episodes  # noqa: E402
from evaluation.observations import vector_after_onset  # noqa: E402
from replay.decisions import (  # noqa: E402
    ewma_labels,
    first_alarm,
    hysteresis,
    k_of_n,
    sticky_last,
    suppress_repeats,
)
from run_v2 import (  # noqa: E402
    EIGHT,
    FAULTS,
    SEED,
    SINGLE,
    bits_at,
    bits_from_class,
    class_from_bits,
    episode_calls,
    fit_logistic,
    metrics,
    stack,
)

EXPECTED_SHA = "bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073"
HORIZONS = (5, 10, 20, 30, 40, 60)
CUTS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def index_windows(episode: dict, window_s: float, stride_s: float = 1.0, max_gap_s: float = 2.5):
    clock = np.asarray(episode["t"], dtype=np.float64)
    if len(clock) < 5:
        return
    start = 0
    next_end = clock[0] + window_s
    for end in range(len(clock)):
        if clock[end] + 1e-9 < next_end:
            continue
        while start < end and clock[start] <= clock[end] - window_s:
            start += 1
        if clock[end] - clock[start] < window_s - 1.5:
            next_end = clock[end] + stride_s
            continue
        segment = clock[start:end + 1]
        if len(segment) >= 2 and float(np.max(np.diff(segment))) > max_gap_s:
            next_end = clock[end] + stride_s
            continue
        yield float(clock[end]), start, end
        next_end = clock[end] + stride_s


def cell_encoding(episodes: dict) -> str:
    values = []
    for episode in episodes.values():
        for event in episode["onsets"]:
            cell = event.get("cell")
            if isinstance(cell, str):
                digits = "".join(char for char in cell if char.isdigit())
                cell = int(digits) if digits else None
            if isinstance(cell, (int, float)):
                values.append(int(cell))
    if not values:
        return "missing"
    if min(values) >= 1 and max(values) <= 4:
        return "one_based"
    if min(values) >= 0 and max(values) <= 3:
        return "zero_based"
    return "mixed"


def cell_index(value, encoding: str):
    if isinstance(value, str):
        digits = "".join(char for char in value if char.isdigit())
        if not digits:
            return None
        value = int(digits)
    if not isinstance(value, (int, float)):
        return None
    index = int(value) - 1 if encoding == "one_based" else int(value)
    return index if 0 <= index <= 3 else None


def compound_group(episode: dict, encoding: str):
    if "+" not in str(episode["y"]):
        return None
    cells = []
    for event in episode["onsets"]:
        index = cell_index(event.get("cell"), encoding)
        if index is not None:
            cells.append(index)
    if not cells:
        for raw in episode.get("fault_cells") or []:
            index = cell_index(raw, encoding)
            if index is not None:
                cells.append(index)
    if len(set(cells)) >= 2:
        return "different_cell"
    if len(set(cells)) == 1:
        return "same_cell"
    return "unknown_cell"


def pack_item(episode, rows, times, bits):
    array = np.vstack(rows)
    label_bits = np.asarray(bits, dtype=np.int8)
    return {
        "split": episode["split"],
        "y": episode["y"],
        "t": np.asarray(times),
        "x": array,
        "bits": label_bits,
        "known": np.asarray([row[0] >= 0 for row in bits]),
    }


def build_windows(episodes: dict):
    sensor, partial, residual, expanded = {}, {}, {}, {}
    for eid, episode in episodes.items():
        clock = np.asarray(episode["t"], dtype=np.float64)
        voltage = np.asarray(episode["v"], dtype=np.float64)
        temp = np.asarray(episode["temp"], dtype=np.float64)
        stage = np.asarray(episode["stage"])
        residual_z = np.asarray(episode["z"], dtype=np.float64)
        buckets = {key: [] for key in ("s", "p", "r", "e", "time", "bits")}
        for t_end, start, stop in index_windows(episode, 20):
            label = bits_at(episode, t_end)
            segment_t = clock[start:stop + 1]
            segment_v = voltage[start:stop + 1]
            segment_temp = temp[start:stop + 1]
            base = window_vector(segment_t, segment_v, segment_temp)
            short_mask = segment_t > t_end - 5.0
            short = window_vector(segment_t[short_mask], segment_v[short_mask], segment_temp[short_mask]) if int(short_mask.sum()) >= 5 else base
            slope_index = [8 * cell + 3 for cell in range(4)]
            extra = np.concatenate([
                short[slope_index],
                short[slope_index] - base[slope_index],
            ])
            stats, valid = z_stats(residual_z[start:stop + 1])
            partial_row = sensor_partial(segment_v, segment_temp).reshape(-1)
            buckets["s"].append(base)
            buckets["p"].append(partial_row)
            buckets["r"].append(np.concatenate([stats.reshape(-1), valid]))
            buckets["e"].append(np.concatenate([base, extra]))
            buckets["time"].append(t_end)
            buckets["bits"].append(label if label is not None else (-1, -1, -1))
        if not buckets["s"]:
            continue
        sensor[eid] = pack_item(episode, buckets["s"], buckets["time"], buckets["bits"])
        partial[eid] = pack_item(episode, buckets["p"], buckets["time"], buckets["bits"])
        residual[eid] = pack_item(episode, buckets["r"], buckets["time"], buckets["bits"])
        expanded[eid] = pack_item(episode, buckets["e"], buckets["time"], buckets["bits"])
    return sensor, partial, residual, expanded


def protocol_matrix(episodes: dict):
    rows = []
    for eid, episode in episodes.items():
        if not episode["t"]:
            continue
        stage = np.asarray(episode["stage"])
        active = stage == "active"
        clock = np.asarray(episode["t"], dtype=np.float64)
        rows.append({
            "id": eid,
            "split": episode["split"],
            "y": episode["y"],
            "x": np.asarray([
                float(active.sum()),
                float(active.mean()) if len(stage) else 0.0,
                float(clock[-1] - clock[0]),
            ]),
        })
    return rows


def fit_rows(rows, splits):
    chosen = [row for row in rows if row["split"] == splits]
    scaler = StandardScaler().fit(np.vstack([row["x"] for row in chosen]))
    model = fit_logistic(scaler.transform(np.vstack([row["x"] for row in chosen])), [row["y"] for row in chosen])
    return scaler, model


def score_rows(rows, split, scaler, model):
    chosen = [row for row in rows if row["split"] == split]
    pred = model.predict(scaler.transform(np.vstack([row["x"] for row in chosen])))
    return metrics([row["y"] for row in chosen], pred, EIGHT)


def logistic_window(packed):
    features, labels = stack(packed, "train", 12, None)
    scaler = StandardScaler().fit(features)
    model = fit_logistic(scaler.transform(features), labels)
    return scaler, model


def score_rule(packed, split, calls_for):
    truth, pred = [], []
    for item in packed.values():
        if item["split"] != split:
            continue
        truth.append(item["y"])
        pred.append(calls_for(item))
    return metrics(truth, pred, EIGHT)


def aligned_proba(model, features, labels):
    proba = model.predict_proba(features)
    order = np.zeros((len(features), len(labels)))
    for column, name in enumerate(model.classes_):
        if name in labels:
            order[:, labels.index(name)] = proba[:, column]
    return order


def multiclass_calls(item, model, scaler):
    order = aligned_proba(model, scaler.transform(item["x"]), EIGHT)
    return [EIGHT[int(index)] for index in order.argmax(axis=1)], order


def positive_proba(model, features):
    proba = model.predict_proba(features)
    classes = list(model.classes_)
    if 1 in classes:
        return proba[:, classes.index(1)]
    return np.zeros(len(features))


def fit_bits(features, bits):
    models = []
    for column in range(3):
        model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=SEED)
        model.fit(features, bits[:, column])
        models.append(model)
    return models


def fit_bits_tree(features, bits):
    from lightgbm import LGBMClassifier

    models = []
    for column in range(3):
        model = LGBMClassifier(
            n_estimators=100, max_depth=6, class_weight="balanced",
            random_state=SEED, n_jobs=1, verbose=-1,
        )
        model.fit(features, bits[:, column])
        models.append(model)
    return models


def cache_bits(packed, models, scaler, split):
    cached = {}
    for eid, item in packed.items():
        if item["split"] != split or not len(item["x"]):
            continue
        features = scaler.transform(item["x"])
        cached[eid] = np.column_stack([positive_proba(model, features) for model in models])
    return cached


def bits_metrics(packed, cached, thresholds, persistence, per_fault=None):
    truth, pred = [], []
    yt, yp = [], []
    persistence = np.asarray(per_fault if per_fault is not None else [persistence] * 3)
    for eid, proba in cached.items():
        fired = np.zeros(3, dtype=int)
        run = np.zeros(3, dtype=int)
        for row in proba >= np.asarray(thresholds):
            run = np.where(row, run + 1, 0)
            fired = np.where(run >= persistence, 1, fired)
        truth.append(packed[eid]["y"])
        pred.append(class_from_bits(fired))
        yt.append(bits_from_class(packed[eid]["y"]))
        yp.append(fired.tolist())
    table = metrics(truth, pred, EIGHT)
    yt = np.asarray(yt)
    yp = np.asarray(yp)
    table["hamming_loss"] = float(hamming_loss(yt, yp))
    table["jaccard_samples"] = float(jaccard_score(yt, yp, average="samples", zero_division=0))
    table["label_macro_f1"] = float(f1_score(yt, yp, average="macro", zero_division=0))
    table["bit_false_positives"] = int(((yp == 1) & (yt == 0)).sum())
    return table


def select_thresholds(packed, cached):
    best = None
    for esr in CUTS:
        for heat in CUTS:
            for leak in CUTS:
                table = bits_metrics(packed, cached, (esr, heat, leak), 3)
                rank = (table["macro_f1"], -table["none_false_alarms"])
                if best is None or rank > best[0]:
                    best = (rank, (esr, heat, leak), table)
    fixed = {
        "half": bits_metrics(packed, cached, (0.5, 0.5, 0.5), 3),
        "v1_reference": bits_metrics(packed, cached, (0.4, 0.6, 0.7), 3),
    }
    return {"selected": best[1], "selected_validation": best[2], "fixed": fixed}


def horizon_table(episodes: dict):
    prepared = []
    coverage = {str(horizon): Counter() for horizon in HORIZONS}
    for eid, episode in episodes.items():
        if not episode["t"]:
            continue
        if not episode["onsets"]:
            for horizon in HORIZONS:
                coverage[str(horizon)][f"no_onset:{episode['y']}"] += 1
            continue
        onset = min(event["t"] for event in episode["onsets"])
        available = {}
        for horizon in HORIZONS:
            vector = vector_after_onset(episode, onset, horizon)
            if vector is None:
                coverage[str(horizon)][f"insufficient:{episode['y']}"] += 1
                continue
            active = {event["fault"] for event in episode["onsets"] if event["t"] <= onset + horizon + 0.5}
            available[horizon] = (vector, class_from_bits(tuple(int(fault in active) for fault in FAULTS)))
            coverage[str(horizon)][f"ready:{episode['y']}"] += 1
        if available:
            prepared.append((eid, episode, available))
    common = [
        (eid, episode, available)
        for eid, episode, available in prepared
        if all(horizon in available for horizon in HORIZONS)
    ]
    report = {"coverage": {key: dict(value) for key, value in coverage.items()}, "by_horizon": {}, "same_episode_validation": {}}
    for horizon in HORIZONS:
        train = [available[horizon] for _eid, episode, available in common if episode["split"] == "train"]
        val = [item for item in common if item[1]["split"] == "val"]
        if len(train) < 20 or len({row[1] for row in train}) < 2:
            report["by_horizon"][str(horizon)] = {"status": "INSUFFICIENT_TRAIN"}
            continue
        features = np.vstack([row[0] for row in train])
        labels = [row[1] for row in train]
        scaler = StandardScaler().fit(features)
        model = fit_logistic(scaler.transform(features), labels)
        truth, pred, episode_truth = [], [], []
        leak_truth, leak_pred = [], []
        for _eid, episode, available in val:
            vector, label_now = available[horizon]
            call = str(model.predict(scaler.transform(vector.reshape(1, -1)))[0])
            truth.append(label_now)
            pred.append(call)
            episode_truth.append(episode["y"])
            leak_truth.append(int("LEAK" in label_now.split("+")))
            leak_pred.append(int("LEAK" in call.split("+")))
        table = metrics(truth, pred, EIGHT)
        table["against_full_episode_label"] = metrics(episode_truth, pred, EIGHT)["macro_f1"]
        support = int(sum(leak_truth))
        table["leak_recall_label_now"] = float(sum(truth_bit and pred_bit for truth_bit, pred_bit in zip(leak_truth, leak_pred)) / support) if support else None
        table["validation_episodes"] = len(val)
        table["train_episodes"] = len(train)
        report["by_horizon"][str(horizon)] = table
        report["same_episode_validation"][str(horizon)] = {
            "macro_f1_label_now": table["macro_f1"],
            "leak_recall_label_now": table["leak_recall_label_now"],
            "n": len(val),
        }
    report["same_episode_count"] = {
        "train": int(sum(item[1]["split"] == "train" for item in common)),
        "val": int(sum(item[1]["split"] == "val" for item in common)),
        "test": int(sum(item[1]["split"] == "test" for item in common)),
    }
    report["test_scored"] = False
    return report


def grouped_metrics(packed, ids, truth, pred):
    groups = {}
    for eid, label, call in zip(ids, truth, pred):
        group = packed.get(eid, {}).get("group")
        if group is None:
            continue
        groups.setdefault(group, {"truth": [], "pred": []})
        groups[group]["truth"].append(label)
        groups[group]["pred"].append(call)
    output = {}
    for name, payload in groups.items():
        esr_leak = [(left, right) for left, right in zip(payload["truth"], payload["pred"]) if left == "ESR+LEAK"]
        output[name] = {
            "n": len(payload["truth"]),
            "exact": int(sum(left == right for left, right in zip(payload["truth"], payload["pred"]))),
            "esr_leak_support": len(esr_leak),
            "esr_leak_correct": int(sum(left == right for left, right in esr_leak)),
        }
    return output


def bootstrap_file(path: Path, labels: tuple[str, ...], draws: int = 1000):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    truth = np.asarray([row["truth"] for row in rows])
    pred = np.asarray([row["prediction"] for row in rows])
    point = metrics(truth, pred, labels)
    rng = np.random.default_rng(SEED)
    scores = []
    rates = []
    for _ in range(draws):
        index = rng.integers(0, len(truth), len(truth))
        table = metrics(truth[index], pred[index], labels)
        scores.append(table["macro_f1"])
        support = table["none_support"]
        rates.append(table["none_false_alarms"] / support if support else 0.0)
    always = np.full(len(truth), "NONE")
    return {
        "n": len(truth),
        "labels": list(labels),
        "macro_f1": point["macro_f1"],
        "macro_f1_ci95": [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))],
        "none_false_alarms": point["none_false_alarms"],
        "none_support": point["none_support"],
        "none_false_alarm_rate": float(point["none_false_alarms"] / point["none_support"]) if point["none_support"] else None,
        "none_false_alarm_rate_ci95": [float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))],
        "always_none_accuracy": float(np.mean(truth == always)),
        "always_none_macro_f1": float(f1_score(truth, always, labels=list(labels), average="macro", zero_division=0)),
    }


def window_metrics(packed, model, scaler):
    truth, pred = [], []
    for item in packed.values():
        if item["split"] != "val":
            continue
        calls, _proba = multiclass_calls(item, model, scaler)
        for call, known, bits in zip(calls, item["known"], item["bits"]):
            if not known:
                continue
            truth.append(class_from_bits(bits))
            pred.append(call)
    return metrics(truth, pred, EIGHT)


def relative_ablation(packed, scaler, model):
    """Score the fitted 32-d model after zeroing relative-voltage and relative-temperature columns.

    This is a validation perturbation of one model, not a refit, so it answers whether those
    coordinates carry the current decision. A refit without them is returned separately.
    """
    rel = [8 * cell + offset for cell in range(4) for offset in (4, 6)]
    truth, pred = [], []
    for item in packed.values():
        if item["split"] != "val":
            continue
        features = item["x"].copy()
        features[:, rel] = 0.0
        order = aligned_proba(model, scaler.transform(features), EIGHT)
        calls = [EIGHT[int(index)] for index in order.argmax(axis=1)]
        truth.append(item["y"])
        pred.append(sticky_last(calls, 3))
    return metrics(truth, pred, EIGHT)


def write_figures(horizons: dict, controls: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = ROOT / "figures"
    destination.mkdir(exist_ok=True)
    labels = [str(horizon) for horizon in HORIZONS]
    values = [horizons["by_horizon"].get(label, {}).get("macro_f1") or 0.0 for label in labels]
    plt.figure(figsize=(6.2, 3.4))
    plt.bar(labels, values, color="#355c4a")
    plt.xlabel("Seconds after the first fault onset")
    plt.ylabel("Validation macro F1")
    plt.tight_layout()
    plt.savefig(destination / "onset_horizons.png", dpi=120)
    plt.close()
    names = [
        "sensor_persistence_3",
        "partial_team_sensor_persistence_3",
        "train_only_residual_persistence_3",
        "expanded_persistence_3",
        "protocol_only",
        "sensor_plus_protocol_audit",
    ]
    plt.figure(figsize=(7.4, 3.6))
    plt.bar(range(len(names)), [controls[name]["macro_f1"] for name in names], color="#355c4a")
    plt.xticks(range(len(names)), ["sensor", "partial 17", "residual", "expanded", "protocol", "combined"], rotation=20)
    plt.ylabel("Validation macro F1")
    plt.tight_layout()
    plt.savefig(destination / "feature_controls.png", dpi=120)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    episodes, extra = stream_episodes(args.data)
    if extra["audit"]["sha256"] != EXPECTED_SHA:
        raise SystemExit("dataset sha256 mismatch")
    print("streamed", extra["audit"]["episodes"], flush=True)
    residual_info = fit_train_baseline_residual(episodes)
    print("residual rows", residual_info["train_baseline_rows"], flush=True)
    encoding = cell_encoding(episodes)
    sensor, partial, residual, expanded = build_windows(episodes)
    for item_id, item in sensor.items():
        item["group"] = compound_group(episodes[item_id], encoding)
    print("windows", len(sensor), flush=True)

    sensor_scaler, sensor_model = logistic_window(sensor)
    partial_scaler, partial_model = logistic_window(partial)
    residual_features, residual_labels = stack(residual, "train", 12, None)
    residual_scaler = StandardScaler().fit(residual_features)
    residual_model = fit_logistic(residual_scaler.transform(residual_features), residual_labels)
    combined_rows = []
    for eid, item in sensor.items():
        episode = episodes[eid]
        stage = np.asarray(episode["stage"])
        active = stage == "active"
        clock = np.asarray(episode["t"], dtype=np.float64)
        protocol = np.asarray([float(active.sum()), float(active.mean()), float(clock[-1] - clock[0])])
        combined_rows.append({
            "split": item["split"], "y": item["y"],
            "x": np.concatenate([item["x"][-1], protocol]),
        })
    protocol_rows = protocol_matrix(episodes)
    protocol_scaler, protocol_model = fit_rows(protocol_rows, "train")
    combined_scaler, combined_model = fit_rows(combined_rows, "train")
    expanded_scaler, expanded_model = logistic_window(expanded)
    relative_columns = [8 * cell + offset for cell in range(4) for offset in (4, 6)]
    without_relative = {}
    for eid, item in sensor.items():
        features = item["x"].copy()
        features[:, relative_columns] = 0.0
        without_relative[eid] = {**item, "x": features}
    without_scaler, without_model = logistic_window(without_relative)

    def calls_of(model, scaler, persistence):
        def _calls(item):
            calls, _proba = multiclass_calls(item, model, scaler)
            return sticky_last(calls, persistence)
        return _calls

    controls = {
        "sensor_persistence_1": score_rule(sensor, "val", calls_of(sensor_model, sensor_scaler, 1)),
        "sensor_persistence_3": score_rule(sensor, "val", calls_of(sensor_model, sensor_scaler, 3)),
        "sensor_final_window": score_rule(sensor, "val", lambda item: multiclass_calls(item, sensor_model, sensor_scaler)[0][-1]),
        "partial_team_sensor_persistence_3": score_rule(partial, "val", calls_of(partial_model, partial_scaler, 3)),
        "train_only_residual_persistence_3": score_rule(residual, "val", calls_of(residual_model, residual_scaler, 3)),
        "expanded_persistence_3": score_rule(expanded, "val", calls_of(expanded_model, expanded_scaler, 3)),
        "without_relative_refit": score_rule(without_relative, "val", calls_of(without_model, without_scaler, 3)),
        "protocol_only": score_rows(protocol_rows, "val", protocol_scaler, protocol_model),
        "sensor_plus_protocol_audit": score_rows(combined_rows, "val", combined_scaler, combined_model),
        "relative_columns_zeroed": relative_ablation(sensor, sensor_scaler, sensor_model),
    }
    controls["window_level_validation"] = window_metrics(sensor, sensor_model, sensor_scaler)
    print("controls", {key: round(value["macro_f1"], 4) for key, value in controls.items()}, flush=True)

    rules = {}
    import joblib
    saved = joblib.load(ROOT / "models" / "experiment_b" / "model.joblib")
    saved_scaler = joblib.load(ROOT / "models" / "experiment_b" / "preprocessing.joblib")
    for persistence in (1, 2, 3, 5):
        rules[f"sticky_{persistence}"] = score_rule(sensor, "val", calls_of(saved, saved_scaler, persistence))
    rules["first_alarm_3"] = score_rule(
        sensor, "val", lambda item: first_alarm(multiclass_calls(item, saved, saved_scaler)[0], 3),
    )
    rules["k3_of_5"] = score_rule(
        sensor, "val", lambda item: k_of_n(multiclass_calls(item, saved, saved_scaler)[0], 3, 5),
    )
    rules["ewma_0.3_sticky_3"] = score_rule(
        sensor, "val",
        lambda item: ewma_labels(multiclass_calls(item, saved, saved_scaler)[1], EIGHT, 0.3, 3),
    )
    rules["hysteresis_0.55_0.35"] = score_rule(
        sensor, "val",
        lambda item: hysteresis(multiclass_calls(item, saved, saved_scaler)[1], EIGHT, 0.55, 0.35),
    )
    rules["suppress_60s_then_sticky_3"] = score_rule(
        sensor, "val",
        lambda item: sticky_last(suppress_repeats(item["t"], multiclass_calls(item, saved, saved_scaler)[0], 60), 3),
    )
    print("rules", {key: round(value["macro_f1"], 4) for key, value in rules.items()}, flush=True)

    features, labels = stack(sensor, "train", 12, None)
    known_bits = []
    for item in sensor.values():
        if item["split"] != "train" or not item["known"].any():
            continue
        mask = item["known"]
        x = item["x"][mask]
        y = item["bits"][mask]
        if len(x) > 12:
            index = np.linspace(0, len(x) - 1, 12).astype(int)
            x, y = x[index], y[index]
        known_bits.append(y)
    bit_labels = np.vstack(known_bits)
    bit_scaler = StandardScaler().fit(features)
    logistic_bits = fit_bits(bit_scaler.transform(features), bit_labels)
    tree_bits = fit_bits_tree(bit_scaler.transform(features), bit_labels)
    logistic_val = cache_bits(sensor, logistic_bits, bit_scaler, "val")
    tree_val = cache_bits(sensor, tree_bits, bit_scaler, "val")
    logistic_choice = select_thresholds(sensor, logistic_val)
    tree_choice = select_thresholds(sensor, tree_val)
    print("multilabel val", logistic_choice["selected"], logistic_choice["selected_validation"]["macro_f1"],
          tree_choice["selected"], tree_choice["selected_validation"]["macro_f1"], flush=True)
    from sklearn.calibration import CalibratedClassifierCV

    def _calibrated(method):
        fitted = []
        transformed = bit_scaler.transform(features)
        for column in range(3):
            base = LogisticRegression(max_iter=400, class_weight="balanced", random_state=SEED)
            model = CalibratedClassifierCV(base, method=method, cv=3)
            model.fit(transformed, bit_labels[:, column])
            fitted.append(model)
        cached = cache_bits(sensor, fitted, bit_scaler, "val")
        return fitted, bits_metrics(sensor, cached, (0.5, 0.5, 0.5), 3)

    calibration = {}
    calibrated_models = {}
    for method in ("sigmoid", "isotonic"):
        try:
            fitted, table = _calibrated(method)
        except ValueError as exc:
            calibration[method] = {"status": "FAILED", "reason": str(exc)}
            continue
        calibrated_models[method] = fitted
        calibration[method] = table
        print("calibration", method, round(table["macro_f1"], 4), flush=True)
    candidates = [
        ("lightgbm_binary", tree_bits, tree_choice["selected"], tree_choice["selected_validation"]),
        ("logistic_binary", logistic_bits, logistic_choice["selected"], logistic_choice["selected_validation"]),
    ]
    for method, fitted in calibrated_models.items():
        candidates.append((f"logistic_{method}", fitted, (0.5, 0.5, 0.5), calibration[method]))
    chosen_name, chosen_models, chosen_thresholds, _chosen_table = max(candidates, key=lambda item: item[3]["macro_f1"])
    test_cache = cache_bits(sensor, chosen_models, bit_scaler, "test")
    multilabel_test = bits_metrics(sensor, test_cache, chosen_thresholds, 3)
    mixed = {}
    source_cache = cache_bits(sensor, chosen_models, bit_scaler, "val")
    base_cut = chosen_thresholds
    for persistence in (1, 2, 3, 5):
        mixed[str(persistence)] = {
            fault: bits_metrics(sensor, source_cache, base_cut, 3, per_fault=[persistence if name == fault else 3 for name in FAULTS])["label_recall"][fault]
            for fault in FAULTS
        }
    print("multilabel test", multilabel_test["macro_f1"], multilabel_test["none_false_alarms"], flush=True)

    horizons = horizon_table(episodes)
    print("horizons", {key: value.get("macro_f1") for key, value in horizons["by_horizon"].items()}, flush=True)

    validation_sensor = {eid: item for eid, item in sensor.items() if item["split"] == "val"}
    ids, truth, pred = episode_calls(validation_sensor, saved, saved_scaler, EIGHT, 3)
    groups = {"validation_saved_lightgbm": grouped_metrics(sensor, ids, truth, pred)}
    test_ids, test_truth, test_pred = [], [], []
    with (ROOT / "results" / "experiment_b_predictions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            test_ids.append(row["episode_id"])
            test_truth.append(row["truth"])
            test_pred.append(row["prediction"])
    for eid in test_ids:
        if eid in sensor:
            sensor[eid]["group"] = compound_group(episodes[eid], encoding)
    groups["test_frozen_predictions"] = grouped_metrics(
        {eid: sensor[eid] for eid in test_ids if eid in sensor}, test_ids, test_truth, test_pred,
    )

    leak5 = horizons["same_episode_validation"].get("5", {}).get("leak_recall_label_now")
    leak60 = horizons["same_episode_validation"].get("60", {}).get("leak_recall_label_now")
    h1 = "SUPPORTED_ON_VALIDATION" if leak5 is not None and leak60 is not None and leak60 >= leak5 + 0.1 else "NOT_SUPPORTED_ON_VALIDATION"
    sensor_f1 = controls["sensor_persistence_3"]["macro_f1"]
    expanded_f1 = controls["expanded_persistence_3"]["macro_f1"]
    h2 = "SUPPORTED_ON_VALIDATION" if expanded_f1 >= sensor_f1 + 0.02 else "NOT_SUPPORTED_ON_VALIDATION"
    h3 = "NOT_SUPPORTED_ON_VALIDATION" if controls["without_relative_refit"]["macro_f1"] + 0.02 >= sensor_f1 else "SUPPORTED_ON_VALIDATION"
    esr_leak_sensor = controls["sensor_persistence_3"]["per_class"]["ESR+LEAK"]["recall"]
    esr_leak_expanded = controls["expanded_persistence_3"]["per_class"]["ESR+LEAK"]["recall"]
    h4 = "SUPPORTED_ON_VALIDATION" if esr_leak_expanded is not None and esr_leak_sensor is not None and esr_leak_expanded >= esr_leak_sensor + 0.1 else "NOT_SUPPORTED_ON_VALIDATION"
    multi_f1 = max(logistic_choice["selected_validation"]["macro_f1"], tree_choice["selected_validation"]["macro_f1"])
    h5 = "SUPPORTED_ON_VALIDATION" if multi_f1 >= sensor_f1 + 0.02 else "NOT_SUPPORTED_ON_VALIDATION"
    best_k = {fault: max(mixed, key=lambda key: mixed[key][fault]["recall"] or -1) for fault in FAULTS}
    h6 = "SUPPORTED_ON_VALIDATION" if len(set(best_k.values())) > 1 else "NOT_SUPPORTED_ON_VALIDATION"
    same = groups["validation_saved_lightgbm"].get("same_cell", {})
    different = groups["validation_saved_lightgbm"].get("different_cell", {})
    h8 = "INSUFFICIENT_GROUPS" if not same or not different else "REPORTED"

    payload = {
        "sha256": extra["audit"]["sha256"],
        "adopted": False,
        "test_policy": "Multilabel validation winner scored once. Other new controls stay on validation.",
        "residual": residual_info,
        "excluded_team_features": EXCLUDED_TEAM_FEATURES,
        "cell_encoding": encoding,
        "feature_names_32": NAMES,
        "controls_validation": controls,
        "decision_rules_validation": rules,
        "horizons": horizons,
        "multilabel": {
            "logistic": {key: logistic_choice[key] for key in ("selected", "selected_validation", "fixed")},
            "lightgbm": {key: tree_choice[key] for key in ("selected", "selected_validation", "fixed")},
            "calibration_validation": calibration,
            "tested": chosen_name,
            "tested_thresholds": chosen_thresholds,
            "test": multilabel_test,
            "per_fault_persistence_validation": mixed,
        },
        "compound_cell_groups": groups,
        "bootstrap_frozen_test": {
            "experiment_a": bootstrap_file(ROOT / "results" / "experiment_a_predictions.csv", SINGLE),
            "experiment_b": bootstrap_file(ROOT / "results" / "experiment_b_predictions.csv", EIGHT),
        },
        "hypotheses": {
            "H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5, "H6": h6,
            "H7": "UNVERIFIED_LOAD_ALIGNMENT", "H8": h8,
            "H6_best_persistence": best_k,
        },
        "ensembles": "SKIPPED_WITH_REASON",
        "additional_architectures": "SKIPPED_WITH_REASON",
        "commanded_injection_limit": "Labels are commanded fault combinations, not independently verified natural faults.",
    }
    write_figures(horizons, controls)
    destination = ROOT / "results" / "gapfill_summary.json"
    destination.write_text(json.dumps(plain(payload), indent=2), encoding="utf-8")
    print("wrote", destination, flush=True)


if __name__ == "__main__":
    main()
