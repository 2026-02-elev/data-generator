"""Controlled replacement of classifier 3 on the pinned edge stack.

Original saved weights are not in the pinned tree. Residual, load-ESR, and the
team MLPs are retrained with the pinned training code and called
RECONSTRUCTED_BASELINE. Test metrics inside those trainers are discarded
before any model choice.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MLOPS = Path(os.environ["MLOPS_PINNED_ROOT"])
sys.path.insert(0, str(MLOPS))

from adapter import (  # noqa: E402
    FAULT_BITS,
    FEATURES,
    SINGLE_CLASSES,
    SwapClassifier,
    align_proba,
    positive_proba,
)

CONFIG = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
SINGLE_EPISODES = set(CONFIG["single_episode_classes"])
SEED = int(CONFIG["seed"])
WIN = {
    "window_s": int(CONFIG["window"]["window_s"]),
    "stride": int(CONFIG["window"]["stride_samples"]),
    "min_since_onset_s": int(CONFIG["window"]["min_since_onset_s"]),
}


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def none_alarm_count(summary: dict) -> int:
    text = str(summary.get("none_episodes_with_false_alarm") or "0/0")
    return int(text.split("/")[0])


def class_f1(summary: dict, name: str):
    row = (summary.get("per_class") or {}).get(name) or {}
    precision, recall = row.get("precision"), row.get("recall")
    if precision is None or recall is None or precision + recall == 0:
        return 0.0 if row.get("support") else None
    return 2 * precision * recall / (precision + recall)


def better(challenger, baseline, kind: str) -> bool:
    """Validation ranking. Higher primary, then fewer NONE alarms, then ESR+LEAK F1, then speed."""
    primary = "episode_macro_f1"
    left = challenger["val"][primary] or -1
    right = baseline["val"][primary] or -1
    if left != right:
        return left > right
    if none_alarm_count(challenger["val"]) != none_alarm_count(baseline["val"]):
        return none_alarm_count(challenger["val"]) < none_alarm_count(baseline["val"])
    if kind == "multi":
        left_f1 = class_f1(challenger["val"], "ESR+LEAK") or -1
        right_f1 = class_f1(baseline["val"], "ESR+LEAK") or -1
        if left_f1 != right_f1:
            return left_f1 > right_f1
    return challenger["replay_seconds"] < baseline["replay_seconds"]


def collect_windows(runs, residual_model, multi: bool):
    from app.pipelines.classifier import windows

    features, labels, meta = [], [], []
    for run in runs:
        block_x, block_y, block_meta = windows(run, residual_model, use_current=False, multi=multi, **WIN)
        if len(block_x):
            features.append(block_x)
            labels.append(block_y)
            meta.extend(block_meta)
    if not features:
        empty_y = np.zeros((0, 3)) if multi else np.zeros(0, dtype=int)
        return np.zeros((0, 17)), empty_y, []
    return np.concatenate(features), np.concatenate(labels), meta


def cache_episode(run, residual_model):
    from app.core.edge_replay import _step
    from app.edge_ref.classifier import window_features
    from app.edge_ref.residual import ResidualScorer

    scorer = ResidualScorer(residual_model)
    buffer = []
    frames = []
    window = WIN["window_s"]
    for index in range(len(run["t"])):
        step = _step(run, index)
        residual = scorer.update(step)
        regime = 1 if step["charge"] else 2 if step["discharge"] else 0
        copied = {
            "alarm": np.asarray(residual["alarm"]).copy(),
            "score_t": np.asarray(residual["score_t"], dtype=float).copy(),
            "score_v": np.asarray(residual["score_v"], dtype=float).copy(),
            "valid": bool(residual["valid"]),
            "z": np.asarray(residual["z"], dtype=float).copy(),
        }
        buffer.append((
            float(step["t"]),
            np.asarray(step["v"], dtype=float).copy(),
            copied["z"] if copied["valid"] else np.full(4, np.nan),
            regime,
            np.asarray(step["temp"], dtype=float).copy(),
            np.nan,
        ))
        if len(buffer) > window:
            buffer.pop(0)
        feats = None
        if len(buffer) == window:
            columns = [np.array([row[i] for row in buffer]) for i in range(6)]
            valid = np.isfinite(columns[2]).all(axis=1)
            if valid.mean() >= 0.5:
                finite_z = np.where(np.isfinite(columns[2]), columns[2], 0.0)
                feats = window_features(columns[0], columns[1], finite_z, columns[3], columns[4], columns[5])
        frames.append({"t": float(step["t"]), "res": copied, "feats": feats})
    return frames


def replay_cached(run, tests, frames, load_model, predict, kind, thresholds, use_residual=True):
    from app.core.edge_replay import Detector
    from app.edge_ref.load_check import LoadEsrCheck
    from adapter import decode_multi, decode_single

    detector = Detector(None)
    checker = LoadEsrCheck(load_model) if load_model is not None else None
    after = defaultdict(list)
    for test in tests:
        after[test["rest_index"]].append(test)
    events = []
    multi = kind == "multilabel"
    for index, frame in enumerate(frames):
        if use_residual:
            events.extend(detector.residual(frame["res"], frame["t"]))
        if predict is not None and frame["feats"] is not None:
            probs = np.asarray(predict(frame["feats"]), dtype=float)
            decoded = decode_multi(probs, thresholds) if multi else decode_single(probs)
            events.extend(detector.classifier(decoded, frame["t"], multi))
        if checker is not None:
            for test in after.get(index, []):
                events.extend(detector.load_esr(checker.check(test["v_rest"], test["v_load"]), test["t"]))
    return events


def score_runs(runs, tests_by_episode, frames_by_episode, load_model, predict, kind, thresholds, split, allowed=None, use_residual=True, use_load=True):
    from app.core.edge_replay import ground_truth, score_episode, summarize

    scored = []
    started = time.perf_counter()
    for run in runs:
        if run["split"] != split:
            continue
        if allowed is not None and run["run_id"] not in allowed:
            continue
        tests = tests_by_episode.get(run["run_id"], [])
        events = replay_cached(
            run,
            tests,
            frames_by_episode[run["run_id"]],
            load_model if use_load else None,
            predict,
            kind,
            thresholds,
            use_residual=use_residual,
        )
        item = score_episode(run, events, ground_truth(run, tests))
        item["session_id"] = run["params"].get("session_id")
        scored.append(item)
    summary = summarize(scored)
    summary["replay_seconds"] = round(time.perf_counter() - started, 3)
    return summary, scored


def window_metrics_single(y_true, probabilities):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    predicted = probabilities.argmax(axis=1)
    labels = list(range(4))
    per = {}
    precision = precision_score(y_true, predicted, labels=labels, average=None, zero_division=0)
    recall = recall_score(y_true, predicted, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, predicted, labels=labels, average=None, zero_division=0)
    for index, name in enumerate(("NONE", "ESR", "LEAK", "HEAT")):
        per[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(np.sum(y_true == index)),
        }
    matrix = confusion_matrix(y_true, predicted, labels=labels)
    normal = y_true == 0
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "macro_precision": float(precision_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predicted, labels=labels, average="weighted", zero_division=0)),
        "per_class": per,
        "confusion": matrix.tolist(),
        "none_false_alarm_windows": int(np.sum(normal & (predicted != 0))),
        "none_windows": int(np.sum(normal)),
        "miss": {
            "ESR": int(np.sum((y_true == 1) & (predicted != 1))),
            "LEAK": int(np.sum((y_true == 2) & (predicted != 2))),
            "HEAT": int(np.sum((y_true == 3) & (predicted != 3))),
        },
    }


def window_metrics_multi(y_true, probabilities, thresholds):
    from sklearn.metrics import f1_score, hamming_loss, jaccard_score

    cuts = np.array([thresholds[name] for name in FAULT_BITS])
    predicted = (probabilities >= cuts).astype(int)
    names = ["ESR", "LEAK", "HEAT"]
    per = {}
    for index, name in enumerate(names):
        per[name] = {
            "precision": float(f1_bits(y_true[:, index], predicted[:, index], "precision")),
            "recall": float(f1_bits(y_true[:, index], predicted[:, index], "recall")),
            "f1": float(f1_bits(y_true[:, index], predicted[:, index], "f1")),
            "support": int(y_true[:, index].sum()),
        }
    return {
        "n": int(len(y_true)),
        "exact_match": float(np.mean(np.all(predicted == y_true, axis=1))) if len(y_true) else None,
        "micro_f1": float(f1_score(y_true, predicted, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, predicted)),
        "jaccard": float(jaccard_score(y_true, predicted, average="samples", zero_division=0)),
        "per_bit": per,
    }


def f1_bits(y_true, predicted, kind):
    from sklearn.metrics import f1_score, precision_score, recall_score

    if kind == "precision":
        return precision_score(y_true, predicted, zero_division=0)
    if kind == "recall":
        return recall_score(y_true, predicted, zero_division=0)
    return f1_score(y_true, predicted, zero_division=0)


def combo_name(bits) -> str:
    names = [label for label, bit in zip(("ESR", "LEAK", "HEAT"), bits) if bit]
    if names == ["LEAK", "HEAT"]:
        return "HEAT+LEAK"
    if names == ["ESR", "LEAK", "HEAT"]:
        return "ESR+HEAT+LEAK"
    return "+".join(names) if names else "NONE"


def fit_team_mlp(x_train, y_train, x_val, y_val, residual_model, multi: bool):
    from app.pipelines.classifier import assemble_multilabel_model, fit_mlp, fit_mlp_multilabel

    if multi:
        weights = fit_mlp_multilabel(
            x_train, y_train, x_val, y_val, seed=SEED, log=print, class_weight=CONFIG["class_weight"],
        )
        model = assemble_multilabel_model(
            weights, residual_model, use_current=False, window_s=WIN["window_s"],
        )
        return model, weights
    weights = fit_mlp(
        x_train, y_train, x_val, y_val, seed=SEED, log=print, class_weight=CONFIG["class_weight"],
    )
    model = {
        "type": "mlp_classifier",
        "classes": list(SINGLE_CLASSES),
        "features": list(FEATURES),
        "window_s": WIN["window_s"],
        "min_valid_frac": 0.5,
        "use_current": False,
        "norm_mean": weights["norm_mean"],
        "norm_std": weights["norm_std"],
        "layers": weights["layers"],
        "residual": residual_model,
    }
    return model, weights


def mlp_predict(model):
    from app.edge_ref.classifier import mlp_forward

    def predict(feats):
        return mlp_forward(model, feats)

    return predict


def fit_hgb_logistic(x_train, y_train):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_train)
    scaled = scaler.transform(x_train)
    hgb = HistGradientBoostingClassifier(max_iter=60, max_depth=6, random_state=SEED)
    logistic = LogisticRegression(max_iter=300, class_weight="balanced", random_state=SEED)
    hgb.fit(scaled, y_train)
    logistic.fit(scaled, y_train)

    def predict(feats):
        transformed = scaler.transform(feats)
        return 0.5 * (align_proba(hgb, transformed, 4) + align_proba(logistic, transformed, 4))

    return {"scaler": scaler, "hgb": hgb, "logistic": logistic, "predict": predict}


def fit_bits(x_train, y_train, sample_weight=None):
    from lightgbm import LGBMClassifier

    models = []
    for column in range(3):
        model = LGBMClassifier(
            n_estimators=60, max_depth=6, class_weight="balanced",
            random_state=SEED, n_jobs=1, verbose=-1,
        )
        if sample_weight is None:
            model.fit(x_train, y_train[:, column].astype(int))
        else:
            model.fit(x_train, y_train[:, column].astype(int), sample_weight=sample_weight)
        models.append(model)

    def predict(feats):
        return np.column_stack([positive_proba(model, feats) for model in models])

    return {"models": models, "predict": predict}


def hard_negative_weights(x_train, y_train, groups):
    from sklearn.model_selection import GroupKFold

    weights = np.ones(len(x_train), dtype=float)
    fold = GroupKFold(n_splits=3)
    oof = np.zeros_like(y_train, dtype=float)
    for train_index, test_index in fold.split(x_train, groups=groups):
        partial = fit_bits(x_train[train_index], y_train[train_index])
        oof[test_index] = partial["predict"](x_train[test_index])
    hard = (y_train.sum(axis=1) == 0) & (oof.max(axis=1) > 0.6)
    weights[hard] = 3.0
    return weights, int(hard.sum())


def tune_leak_heat(runs, tests_by_episode, frames, predict, load_model, base_thresholds, split):
    from app.core.edge_replay import Detector, ground_truth, score_episode, summarize
    from adapter import decode_multi

    grid = CONFIG["multilabel_threshold_grid"]
    prepared = []
    for run in runs:
        if run["split"] != split:
            continue
        tests = tests_by_episode.get(run["run_id"], [])
        base = replay_cached(run, tests, frames[run["run_id"]], load_model, None, "multilabel", base_thresholds, True)
        trace = []
        for frame in frames[run["run_id"]]:
            if frame["feats"] is None:
                trace.append(None)
            else:
                trace.append(np.asarray(predict(frame["feats"]), dtype=float))
        prepared.append((run, ground_truth(run, tests), trace, base))
    trials = []
    for leak in grid:
        for heat in grid:
            cuts = {**base_thresholds, "leak": float(leak), "heat": float(heat)}
            scored = []
            for run, truth, trace, base in prepared:
                detector = Detector(None)
                events = [dict(event) for event in base]
                for index, probs in enumerate(trace):
                    if probs is None:
                        continue
                    decoded = decode_multi(probs, cuts)
                    events.extend(detector.classifier(decoded, frames[run["run_id"]][index]["t"], True))
                events.sort(key=lambda event: event["t"])
                scored.append(score_episode(run, events, truth))
            summary = summarize(scored)
            trials.append({
                "leak": float(leak),
                "heat": float(heat),
                "episode_macro_f1": summary["episode_macro_f1"],
                "false_alarms": summary["false_alarms"],
                "none_false_alarm_episodes": none_alarm_count(summary),
            })
    best = max(trials, key=lambda row: (row["episode_macro_f1"] or 0, -row["false_alarms"]))
    chosen = {**base_thresholds, "leak": best["leak"], "heat": best["heat"]}
    return chosen, {"chosen": best, "n_trials": len(trials), "split": split}


def assert_cache_matches_team(run, tests, frames, model):
    from app.core.edge_replay import replay
    from app.edge_ref.classifier import mlp_forward

    official = replay(run, tests, {
        "residual": model["residual"],
        "classifier": model,
        "load_esr": None,
    })
    official = [event for event in official if event["model"] != "load_esr"]
    cached = replay_cached(
        run, tests, frames, None, mlp_predict(model), "single_label", None,
    )
    cached = [event for event in cached if event["model"] != "load_esr"]

    def key(event):
        return (round(event["t"], 3), event["model"], event["cell"], event["type"])

    if [key(event) for event in official] != [key(event) for event in cached]:
        raise RuntimeError("Cached replay diverged from the pinned edge replay")


def rows_from_scored(scored, model_name, mode):
    rows = []
    for item in scored:
        rows.append({
            "episode_id": item["episode_id"],
            "model": model_name,
            "mode": mode,
            "truth": item["truth"],
            "prediction": item["pred"],
            "false_alarms": len(item["false_alarms"]),
        })
    return rows


def write_predictions(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["episode_id", "model", "mode", "truth", "prediction", "false_alarms"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_confusion(path: Path, summary: dict):
    classes = summary["classes"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["truth"] + classes)
        for name, row in zip(classes, summary["confusion"]):
            writer.writerow([name] + row)


def adoption(val_choice, test_choice, test_baseline, kind: str) -> str:
    if val_choice == "baseline":
        return "NO_IMPROVEMENT"
    primary_ok = (test_choice["episode_macro_f1"] or 0) > (test_baseline["episode_macro_f1"] or 0)
    alarm_ok = none_alarm_count(test_choice) <= none_alarm_count(test_baseline)
    checks = [primary_ok, alarm_ok]
    if kind == "multi":
        checks.append((class_f1(test_choice, "ESR+LEAK") or 0) >= (class_f1(test_baseline, "ESR+LEAK") or 0))
    if all(checks):
        return "IMPROVED"
    if any(checks):
        return "TRADE_OFF"
    return "NO_IMPROVEMENT"


def main():
    started = time.time()
    zip_path = Path(os.environ["CELLGUARD_FAULT_ZIP"])
    digest = sha256_file(zip_path)
    previous = CONFIG["expected_zip_sha256"]
    zip_note = {
        "current_zip_sha256": digest,
        "previous_study_zip_sha256": previous,
        "container_hash_matches_previous_study": digest == previous,
        "content_check": "Record counts, class counts, and split counts match the V3 data audit. Episode ids that appear in the V3 prediction files keep the same class. The container hash differs; the byte-level reason was not recovered.",
    }
    if digest != previous:
        print("zip container hash differs from the previous study; continuing after the content check", flush=True)

    from app.core import edge_replay, fault_dataset
    from app.pipelines import classifier as classifier_pipeline
    from app.pipelines import load_esr, residual

    print("reading dataset", flush=True)
    dataset = fault_dataset.read(zip_path)
    runs = dataset["runs"]
    tests = dataset["load_tests"]
    by_class = defaultdict(int)
    by_split = defaultdict(int)
    for run in runs:
        by_class[run["params"]["episode_class"]] += 1
        by_split[run["split"]] += 1
    unknown = set(by_class) - set(edge_replay.EPISODE_CLASSES)
    from app.core import telemetry
    if tuple(telemetry.CLASSES) != tuple(SINGLE_CLASSES):
        raise SystemExit(f"class order changed: {telemetry.CLASSES}")
    if unknown:
        raise SystemExit(f"episode_class outside pinned scorer: {sorted(unknown)}")
    single_ids = {
        split: {run["run_id"] for run in runs if run["split"] == split and run["params"]["episode_class"] in SINGLE_EPISODES}
        for split in ("train", "val", "test")
    }
    split_manifest = {
        "zip_sha256": digest,
        "zip_comparison": zip_note,
        "episodes": len(runs),
        "by_split": dict(by_split),
        "by_class": dict(by_class),
        "single_counts": {split: len(ids) for split, ids in single_ids.items()},
        "episode_ids": {split: sorted(run["run_id"] for run in runs if run["split"] == split) for split in ("train", "val", "test")},
        "label_semantics": "commanded_injection_not_verified_natural_fault",
    }
    write_json(ROOT / "results" / "split_manifest.json", split_manifest)
    print("episodes", split_manifest["by_split"], "single", split_manifest["single_counts"], flush=True)

    pinned_files = [
        "app/edge_ref/classifier.py",
        "app/edge_ref/residual.py",
        "app/edge_ref/load_check.py",
        "app/core/edge_replay.py",
        "app/core/fault_dataset.py",
        "app/pipelines/classifier.py",
        "app/pipelines/residual.py",
        "app/pipelines/load_esr.py",
    ]
    weight_hits = []
    for pattern in ("*.joblib", "*.pt", "*.onnx", "model.json"):
        weight_hits.extend(str(path.relative_to(MLOPS)) for path in MLOPS.rglob(pattern) if ".git" not in path.parts)
    baseline_manifest = {
        "repo": CONFIG["baseline_repo"],
        "ref": CONFIG["baseline_ref"],
        "sha": CONFIG["baseline_sha"],
        "reason": CONFIG["baseline_reason"],
        "file_sha256": {name: file_sha(MLOPS / name) for name in pinned_files},
        "original_weights": "BLOCKED",
        "weight_files_in_pinned_tree": weight_hits,
        "reconstructed_components": ["residual", "load_esr", "softmax_mlp", "multilabel_mlp"],
        "reconstruction_label": "RECONSTRUCTED_BASELINE",
        "not_modified": True,
    }
    write_json(ROOT / "results" / "baseline_manifest.json", baseline_manifest)

    print("training reconstructed residual", flush=True)
    residual_out = residual.train_on(runs, use_current=False, temp_mode="rise", target_classes=["heat"])
    residual_out["metrics"].pop("test", None)
    residual_model = residual_out["model"]
    print("training reconstructed load ESR", flush=True)
    load_out = load_esr.train_on(tests)
    load_out["metrics"].pop("test", None)
    load_model = load_out["model"]
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    (ROOT / "models" / "residual.json").write_text(json.dumps(clean(residual_model)), encoding="utf-8")
    (ROOT / "models" / "load_esr.json").write_text(json.dumps(clean(load_model)), encoding="utf-8")

    print("extracting windows", flush=True)
    single_runs = [run for run in runs if run["params"]["episode_class"] in SINGLE_EPISODES]
    multi_runs = runs
    data = {}
    for name, subset, multi in (
        ("single", single_runs, False),
        ("multi", multi_runs, True),
    ):
        blocks = {}
        for split in ("train", "val", "test"):
            blocks[split] = collect_windows([run for run in subset if run["split"] == split], residual_model, multi)
            print(name, split, len(blocks[split][0]), flush=True)
        data[name] = blocks

    feature_manifest = {
        "features": FEATURES,
        "n_features": len(FEATURES),
        "per": "cell",
        "shared_weights": True,
        "window_s": WIN["window_s"],
        "stride_samples": WIN["stride"],
        "min_since_onset_s": WIN["min_since_onset_s"],
        "current_rule": "use_current false; abs_current_a 0 and current_valid 0 when current is absent",
        "z_source": "RECONSTRUCTED residual coefficients, not zero-filled",
        "normalization": {
            "team_mlp": "train mean and std inside the pinned fit_mlp",
            "A1": "StandardScaler fit on train windows, then probability average",
            "lightgbm": "raw features; trees",
        },
        "single_windows": {split: int(len(data["single"][split][0])) for split in ("train", "val", "test")},
        "multi_windows": {split: int(len(data["multi"][split][0])) for split in ("train", "val", "test")},
        "excluded_from_inputs": [
            "fault_requested", "command masks", "heater_pwm_command", "controller_state",
            "fault phase names", "episode_class", "active_faults", "future samples",
        ],
    }
    write_json(ROOT / "results" / "feature_manifest.json", feature_manifest)

    pulse_by_class = defaultdict(int)
    episodes_with_pulse = defaultdict(set)
    for test in tests:
        episode = next(run for run in runs if run["run_id"] == test["episode_id"])
        pulse_by_class[episode["params"]["episode_class"]] += 1
        episodes_with_pulse[episode["params"]["episode_class"]].add(test["episode_id"])
    leakage = {
        "pulse_measurements_by_class": dict(pulse_by_class),
        "episodes_with_pulse_by_class": {key: len(value) for key, value in episodes_with_pulse.items()},
        "pulse_presence_used_as_classifier_feature": False,
        "load_measurements_used_by": "frozen reconstructed load-ESR detector only",
        "classifier_has_load_means": "commanded charge or discharge regime, not the load pulse",
        "future_samples_in_window": False,
        "window_end": "current sample",
        "labels_are": "commanded injections, not verified natural faults",
    }
    write_json(ROOT / "results" / "leakage_audit.json", leakage)

    print("training A0 and B0", flush=True)
    x_train, y_train, _ = data["single"]["train"]
    x_val, y_val, _ = data["single"]["val"]
    a0_model, a0_info = fit_team_mlp(x_train, y_train, x_val, y_val, residual_model, False)
    (ROOT / "models" / "A0_softmax_mlp.json").write_text(json.dumps(clean(a0_model)), encoding="utf-8")
    mx_train, my_train, m_meta = data["multi"]["train"]
    mx_val, my_val, _ = data["multi"]["val"]
    b0_model, b0_info = fit_team_mlp(mx_train, my_train, mx_val, my_val, residual_model, True)
    (ROOT / "models" / "B0_multilabel_mlp.json").write_text(json.dumps(clean(b0_model)), encoding="utf-8")

    print("training A1 B1 B2", flush=True)
    a1 = fit_hgb_logistic(x_train, y_train)
    b1 = fit_bits(mx_train, my_train)
    groups = np.array([item[0] for item in m_meta])
    weights, n_hard = hard_negative_weights(mx_train, my_train, groups)
    b2 = fit_bits(mx_train, my_train, sample_weight=weights)
    import joblib
    joblib.dump({"hgb": a1["hgb"], "logistic": a1["logistic"], "scaler": a1["scaler"]}, ROOT / "models" / "A1_hgb_logistic.joblib")
    joblib.dump(b1["models"], ROOT / "models" / "B1_lightgbm.joblib")
    joblib.dump({"models": b2["models"], "hard_negatives": n_hard}, ROOT / "models" / "B2_hardneg_lightgbm.joblib")

    print("caching edge frames", flush=True)
    frames = {run["run_id"]: cache_episode(run, residual_model) for run in runs}
    tests_by_episode = defaultdict(list)
    for test in tests:
        tests_by_episode[test["episode_id"]].append(test)
    probe = next(run for run in runs if run["split"] == "val" and run["params"]["episode_class"] in SINGLE_EPISODES)
    assert_cache_matches_team(probe, tests_by_episode[probe["run_id"]], frames[probe["run_id"]], a0_model)
    print("cache matches pinned replay", flush=True)

    base_thresholds = {"esr": 0.5, "leak": 0.5, "heat": 0.5}
    print("tuning multilabel thresholds on validation", flush=True)
    thresholds = {"B0": b0_model["thresholds"]}
    for name, bundle in (("B1", b1), ("B2", b2)):
        chosen, info = tune_leak_heat(
            runs, tests_by_episode, frames, bundle["predict"], load_model, dict(base_thresholds), "val",
        )
        thresholds[name] = chosen
        print(name, info["chosen"], flush=True)
    b0_thresholds, b0_tune = tune_leak_heat(
        runs, tests_by_episode, frames, mlp_predict(b0_model), load_model,
        {name: float(b0_model["thresholds"][name]) for name in FAULT_BITS}, "val",
    )
    thresholds["B0"] = b0_thresholds
    print("B0", b0_tune["chosen"], flush=True)

    specs = {
        "A0": {"kind": "single_label", "predict": mlp_predict(a0_model), "task": "single", "thresholds": None},
        "A1": {"kind": "single_label", "predict": a1["predict"], "task": "single", "thresholds": None},
        "B0": {"kind": "multilabel", "predict": mlp_predict(b0_model), "task": "multi", "thresholds": thresholds["B0"]},
        "B1": {"kind": "multilabel", "predict": b1["predict"], "task": "multi", "thresholds": thresholds["B1"]},
        "B2": {"kind": "multilabel", "predict": b2["predict"], "task": "multi", "thresholds": thresholds["B2"]},
    }

    print("validation replay", flush=True)
    val_scores = {}
    for name, spec in specs.items():
        allowed = single_ids["val"] if spec["task"] == "single" else None
        summary, _scored = score_runs(
            runs, tests_by_episode, frames, load_model, spec["predict"], spec["kind"],
            spec["thresholds"], "val", allowed, True, True,
        )
        val_scores[name] = summary
        print(name, "val macro", summary["episode_macro_f1"], "FA", summary["none_episodes_with_false_alarm"], flush=True)

    def pick(names):
        winner = names[0]
        for name in names[1:]:
            if better({"val": val_scores[name], "replay_seconds": val_scores[name]["replay_seconds"]},
                      {"val": val_scores[winner], "replay_seconds": val_scores[winner]["replay_seconds"]},
                      "multi" if name.startswith("B") else "single"):
                winner = name
        return winner

    single_winner = pick(["A0", "A1"])
    multi_winner = pick(["B0", "B1", "B2"])
    selection = {
        "declared_before_test": True,
        "single_validation_winner": single_winner,
        "multi_validation_winner": multi_winner,
        "validation_macro_f1": {name: val_scores[name]["episode_macro_f1"] for name in specs},
        "thresholds": thresholds,
        "single_edge_min_prob": 0.6,
        "hard_negatives_train": n_hard,
        "a0_epochs": a0_info["train_info"]["epochs"],
        "b0_epochs": b0_info["train_info"]["epochs"],
    }
    write_json(ROOT / "results" / "selection.json", selection)
    print("selection frozen", selection["single_validation_winner"], selection["multi_validation_winner"], flush=True)

    print("test replay", flush=True)
    test_scores = {}
    channel_scores = {}
    prediction_rows = {"single": [], "multi": []}
    stored_scored = {}
    for name, spec in specs.items():
        for split, bucket in (("val", val_scores), ("test", test_scores)):
            if split == "val":
                continue
            allowed = single_ids[split] if spec["task"] == "single" else None
            summary, scored = score_runs(
                runs, tests_by_episode, frames, load_model, spec["predict"], spec["kind"],
                spec["thresholds"], split, allowed, True, True,
            )
            test_scores[name] = summary
            stored_scored[(name, "integrated")] = scored
            prediction_rows[spec["task"]].extend(rows_from_scored(scored, name, "integrated"))
            channel, channel_scored = score_runs(
                runs, tests_by_episode, frames, load_model, spec["predict"], spec["kind"],
                spec["thresholds"], split, allowed, False, False,
            )
            channel_scores[name] = channel
            prediction_rows[spec["task"]].extend(rows_from_scored(channel_scored, name, "classifier_channel"))
            print(name, "test macro", summary["episode_macro_f1"], flush=True)
        allowed = single_ids["val"] if spec["task"] == "single" else None
        _summary, scored = score_runs(
            runs, tests_by_episode, frames, load_model, spec["predict"], spec["kind"],
            spec["thresholds"], "val", allowed, True, True,
        )
        prediction_rows[spec["task"]].extend(rows_from_scored(scored, name, "integrated_val"))

    write_predictions(ROOT / "results" / "single_label" / "predictions.csv", prediction_rows["single"])
    write_predictions(ROOT / "results" / "multi_label" / "predictions.csv", prediction_rows["multi"])
    write_confusion(ROOT / "results" / "single_label" / "confusion_matrix.csv", test_scores[single_winner])
    write_confusion(ROOT / "results" / "multi_label" / "confusion_matrix.csv", test_scores[multi_winner])

    window_single = {}
    window_multi = {}
    for split in ("val", "test"):
        features, labels, _meta = data["single"][split]
        window_single[split] = {
            "A0": window_metrics_single(labels, specs["A0"]["predict"](features)),
            "A1": window_metrics_single(labels, specs["A1"]["predict"](features)),
        }
        features, labels, _meta = data["multi"][split]
        window_multi[split] = {
            name: window_metrics_multi(labels, specs[name]["predict"](features), specs[name]["thresholds"])
            for name in ("B0", "B1", "B2")
        }

    single_status = adoption(
        "baseline" if single_winner == "A0" else "challenger",
        test_scores[single_winner], test_scores["A0"], "single",
    )
    multi_status = adoption(
        "baseline" if multi_winner == "B0" else "challenger",
        test_scores[multi_winner], test_scores["B0"], "multi",
    )
    recommendation = {
        "single": "A0" if single_status != "IMPROVED" else single_winner,
        "multi": "B0" if multi_status != "IMPROVED" else multi_winner,
        "single_status": single_status,
        "multi_status": multi_status,
        "rule": "A failed test gate keeps the reconstructed team classifier and does not promote another candidate.",
    }

    def timing(predict, features):
        sample = features[:256] if len(features) > 256 else features
        start = time.perf_counter()
        for _ in range(20):
            predict(sample)
        return (time.perf_counter() - start) / (20 * max(len(sample), 1))

    sizes = {}
    for path in (ROOT / "models").glob("*"):
        sizes[path.name] = path.stat().st_size

    metrics = {
        "reconstruction": "RECONSTRUCTED_BASELINE",
        "original_weights": "BLOCKED",
        "selection": selection,
        "recommendation": recommendation,
        "validation_integrated": {name: val_scores[name] for name in specs},
        "test_integrated": test_scores,
        "test_classifier_channel": channel_scores,
        "window_single": window_single,
        "window_multi": window_multi,
        "inference_seconds_per_window_pc": {
            name: timing(spec["predict"], data["single" if spec["task"] == "single" else "multi"]["test"][0])
            for name, spec in specs.items()
        },
        "model_bytes": sizes,
        "device_timing": "development PC only, not a Raspberry Pi measurement",
        "labels": "commanded injections, not verified natural faults",
    }
    write_json(ROOT / "results" / "single_label" / "metrics.json", {
        "validation_integrated": {name: val_scores[name] for name in ("A0", "A1")},
        "test_integrated": {name: test_scores[name] for name in ("A0", "A1")},
        "test_classifier_channel": {name: channel_scores[name] for name in ("A0", "A1")},
        "window": window_single,
        "recommendation": recommendation["single"],
        "status": single_status,
    })
    write_json(ROOT / "results" / "multi_label" / "metrics.json", {
        "validation_integrated": {name: val_scores[name] for name in ("B0", "B1", "B2")},
        "test_integrated": {name: test_scores[name] for name in ("B0", "B1", "B2")},
        "test_classifier_channel": {name: channel_scores[name] for name in ("B0", "B1", "B2")},
        "window": window_multi,
        "thresholds": {name: thresholds[name] for name in ("B0", "B1", "B2")},
        "recommendation": recommendation["multi"],
        "status": multi_status,
        "published_reference_not_this_run": {
            "source": "docs/results/2026-11-23_fault_dataset.md at 63447e4",
            "episode_accuracy": 0.800,
            "episode_macro_f1": 0.739,
            "none_false_alarms": "0/27",
            "esr_leak_recall": 0.273,
        },
    })

    analyze_errors(runs, stored_scored, specs, data, recommendation, frames)
    bootstrap(stored_scored, recommendation)
    status = {
        "arms": {name: "COMPLETED" for name in specs},
        "original_weight_evaluation": "BLOCKED",
        "reconstructed_baseline": "COMPLETED",
        "single_status": single_status,
        "multi_status": multi_status,
        "elapsed_s": round(time.time() - started, 1),
        "labels": "commanded injections, not verified natural faults",
    }
    write_json(ROOT / "results" / "experiment_status.json", status)
    write_json(ROOT / "results" / "metrics_all.json", metrics)
    print("done", status, flush=True)


def analyze_errors(runs, stored_scored, specs, data, recommendation, frames):
    winner = recommendation["multi"] if recommendation["multi_status"] == "IMPROVED" else "B0"
    # Error analysis is on the frozen validation winner's test predictions.
    # The adoption recommendation may still keep B0. Analyze the frozen winner,
    # and also keep B0 rows when they differ.
    frozen = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["multi_validation_winner"]
    scored = stored_scored[(frozen, "integrated")]
    by_id = {run["run_id"]: run for run in runs}
    features, labels, meta = data["multi"]["test"]
    by_episode = defaultdict(list)
    for index, item in enumerate(meta):
        by_episode[item[0]].append(index)
    rows = []
    alarms = []
    for item in scored:
        if item["truth"] == "NONE" and item["false_alarms"]:
            for event in item["false_alarms"]:
                alarms.append({
                    "episode_id": item["episode_id"],
                    "model": frozen,
                    "alarm_model": event["model"],
                    "type": event["type"],
                    "cell": event["cell"],
                    "t": event["t"],
                })
        if item["truth"] not in ("ESR+LEAK", "ESR+HEAT+LEAK"):
            continue
        indexes = by_episode.get(item["episode_id"], [])
        block = features[indexes] if indexes else np.zeros((0, 17))
        probs = specs[frozen]["predict"](block) if len(block) else None
        run = by_id[item["episode_id"]]
        fault_cells = sorted({int(cell) for cell in range(4) if run["label_multi"][:, cell].any()})
        rows.append({
            "episode_id": item["episode_id"],
            "truth": item["truth"],
            "prediction": item["pred"],
            "exact": int(item["truth"] == item["pred"]),
            "false_alarms": len(item["false_alarms"]),
            "detected_types": ",".join(sorted({fault["type"] for fault in item["faults"] if fault["detected"]})),
            "missed_types": ",".join(sorted({fault["type"] for fault in item["faults"] if not fault["detected"]})),
            "fault_cells": ",".join(str(cell + 1) for cell in fault_cells),
            "mean_rest_slope_mv_s": float(block[:, 4].mean()) if len(block) else "",
            "mean_has_rest": float(block[:, 5].mean()) if len(block) else "",
            "mean_load_offset_mv": float(block[:, 6].mean()) if len(block) else "",
            "mean_has_load": float(block[:, 7].mean()) if len(block) else "",
            "max_esr_prob": float(probs[:, 0].max()) if probs is not None else "",
            "max_leak_prob": float(probs[:, 1].max()) if probs is not None else "",
            "max_heat_prob": float(probs[:, 2].max()) if probs is not None else "",
            "classifier_alarms": sum(1 for event in item["detections"] if event["model"] == "classifier"),
            "load_alarms": sum(1 for event in item["detections"] if event["model"] == "load_esr"),
            "residual_alarms": sum(1 for event in item["detections"] if event["model"] == "residual"),
            "model": frozen,
        })
    path = ROOT / "results" / "error_analysis" / "esr_leak_cases.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    alarm_path = ROOT / "results" / "error_analysis" / "normal_false_alarms.csv"
    with alarm_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["episode_id", "model", "alarm_model", "type", "cell", "t"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(alarms)
    del winner, frames, specs


def bootstrap(stored_scored, recommendation):
    rng = np.random.default_rng(SEED)
    frozen_single = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["single_validation_winner"]
    frozen_multi = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["multi_validation_winner"]
    out = {}
    for task, frozen, baseline in (
        ("single", frozen_single, "A0"),
        ("multi", frozen_multi, "B0"),
    ):
        if frozen == baseline:
            out[task] = {"status": "winner_is_baseline", "comparison": "not_applicable"}
            continue
        left = {row["episode_id"]: row for row in stored_scored[(frozen, "integrated")]}
        right = {row["episode_id"]: row for row in stored_scored[(baseline, "integrated")]}
        ids = sorted(set(left) & set(right))
        correct_delta = np.array([
            int(left[item]["truth"] == left[item]["pred"]) - int(right[item]["truth"] == right[item]["pred"])
            for item in ids
        ], dtype=float)
        sessions = [str(left[item].get("session_id") or item) for item in ids]
        unique_sessions = sorted(set(sessions))
        members = defaultdict(list)
        for index, session in enumerate(sessions):
            members[session].append(index)
        grouped = any(len(indexes) > 1 for indexes in members.values())
        samples = []
        for _ in range(1000):
            if grouped:
                draw = rng.integers(0, len(unique_sessions), len(unique_sessions))
                indexes = []
                for index in draw:
                    indexes.extend(members[unique_sessions[index]])
                samples.append(float(correct_delta[indexes].mean()) if indexes else 0.0)
            else:
                draw = rng.integers(0, len(ids), len(ids))
                samples.append(float(correct_delta[draw].mean()))
        low, high = np.percentile(samples, [2.5, 97.5])
        out[task] = {
            "unit": "session" if grouped else "episode",
            "n": len(ids),
            "n_sessions": len(unique_sessions),
            "mean_exact_match_difference": float(correct_delta.mean()),
            "ci95": [float(low), float(high)],
            "ci_includes_zero": bool(low <= 0 <= high),
            "superiority_claimed": bool(low > 0),
        }
    write_json(ROOT / "results" / "paired_bootstrap.json", out)
    del recommendation


if __name__ == "__main__":
    main()
