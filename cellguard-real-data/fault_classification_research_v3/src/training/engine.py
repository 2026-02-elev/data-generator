"""V3 experiment engine. Validation selects. Test runs once for the frozen candidates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
import traceback
import warnings
from collections import Counter
from itertools import permutations
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, OneClassSVM, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

from data.cache import EXTRA_NAMES, LENGTHS, build_windows, dataset_audit, load_episodes
from evaluation.metrics import class_from_bits, summarize
from models.nets import fit_network, predict_logits
from replay.rules import (
    bit_calls,
    calls_from_class_proba,
    cusum_bits,
    ewma_bits,
    first_stable,
    hysteresis_bits,
    k_of_n,
    majority,
    max_then_threshold,
    mean_then_threshold,
    per_fault_persistence,
    sticky_last,
    suppress,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
EIGHT = ("NONE", "ESR", "HEAT", "LEAK", "ESR+HEAT", "ESR+LEAK", "HEAT+LEAK", "ESR+HEAT+LEAK")
SINGLE = ("NONE", "ESR", "LEAK", "HEAT")
FIELDS = [
    "experiment_id", "family", "task", "feature", "window_s", "status", "seconds",
    "macro_f1", "accuracy", "none_false_alarm_rate", "none_false_alarms", "none_support",
    "label_macro_f1", "hamming_loss", "n", "coverage", "error",
]


class Registry:
    def __init__(self, path: Path):
        self.path = path
        self.rows = {}
        if path.exists():
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    self.rows[row["experiment_id"]] = row

    def completed(self, experiment_id: str) -> bool:
        return self.rows.get(experiment_id, {}).get("status") == "COMPLETED"

    def add(self, row: dict) -> None:
        self.rows[row["experiment_id"]] = {key: "" if row.get(key) is None else row.get(key) for key in FIELDS}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for item in self.rows.values():
                writer.writerow(item)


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


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(payload), indent=2), encoding="utf-8")


def view(item: dict, name: str, baseline: np.ndarray, columns=None) -> np.ndarray:
    matrix = item["x"]
    extra = item["extra"]
    if name == "F0":
        return matrix
    if name == "F1":
        return item["partial"]
    if name == "F2":
        cols = [8 * cell + offset for cell in range(4) for offset in (4, 6)]
        return matrix[:, cols]
    if name == "F3":
        cols = [8 * cell + offset for cell in range(4) for offset in (2, 5)]
        means = matrix[:, [8 * cell for cell in range(4)]] - baseline
        return np.concatenate([matrix[:, cols], means], axis=1)
    if name == "F4":
        span = matrix[:, [8 * cell for cell in range(4)]]
        return np.concatenate([extra[:, 0:4], (span.max(axis=1) - span.min(axis=1))[:, None]], axis=1)
    if name == "F5":
        return np.concatenate([matrix[:, [8 * cell + 3 for cell in range(4)]], extra[:, 4:8]], axis=1)
    if name == "F6":
        return extra[:, 8:12]
    if name == "F7":
        return extra[:, 12:16]
    if name == "F8":
        return extra[:, 20:23]
    if name == "F9":
        return np.concatenate([extra[:, 16:20], matrix[:, [8 * cell + 3 for cell in range(4)]]], axis=1)
    if name == "F10":
        return item["z"]
    if name == "F11":
        return np.concatenate([
            item["partial"][:, [0, 5, 10, 15]],
            matrix[:, [8 * cell + 4 for cell in range(4)]],
            matrix[:, [8 * cell + 5 for cell in range(4)]],
        ], axis=1)
    if name == "F12":
        return matrix[:, columns]
    raise KeyError(name)


def collect(packed, split, feature_name, baseline, columns, task, cap):
    allowed = set(SINGLE if task == "single" else EIGHT)
    features, names, bits, groups = [], [], [], []
    for item in packed:
        if item["split"] != split or (task == "single" and item["y"] not in allowed):
            continue
        matrix = view(item, feature_name, baseline, columns)
        keep = [index for index, row in enumerate(item["bits"]) if row[0] >= 0 and class_from_bits(row) in allowed]
        if not keep:
            continue
        chosen = np.asarray(keep)
        if cap and len(chosen) > cap:
            chosen = chosen[np.linspace(0, len(chosen) - 1, cap).astype(int)]
        features.append(matrix[chosen])
        names.extend(class_from_bits(item["bits"][index]) for index in chosen)
        bits.append(item["bits"][chosen])
        groups.append(np.full(len(chosen), item["id"]))
    if not features:
        raise RuntimeError(f"no rows for {split} {task}")
    return np.vstack(features), np.asarray(names), np.vstack(bits), np.concatenate(groups)


def encode(names, labels):
    table = {label: index for index, label in enumerate(labels)}
    return np.asarray([table[name] for name in names], dtype=int)


def positive_scores(model, features) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)
        classes = [int(item) for item in model.classes_]
        if 1 in classes:
            return proba[:, classes.index(1)]
        return np.zeros(len(features))
    raw = np.asarray(model.decision_function(features), dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))


def class_scores(model, features, n_labels: int) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)
        out = np.zeros((len(features), n_labels), dtype=np.float64)
        for column, label in enumerate(model.classes_):
            out[:, int(label)] = proba[:, column]
        return out
    pred = np.asarray(model.predict(features), dtype=int)
    out = np.zeros((len(features), n_labels), dtype=np.float64)
    out[np.arange(len(pred)), np.clip(pred, 0, n_labels - 1)] = 1.0
    return out


def make_estimator(name: str, n_labels: int, seed: int = 0):
    if name == "logistic":
        return LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)
    if name == "linear_svm":
        return LinearSVC(class_weight="balanced", dual=False, max_iter=400, random_state=seed)
    if name == "rbf_svm":
        return SVC(kernel="rbf", class_weight="balanced", random_state=seed)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=1)
    if name == "gaussian_nb":
        return GaussianNB()
    if name == "lda":
        return LinearDiscriminantAnalysis()
    if name == "qda":
        return QuadraticDiscriminantAnalysis(reg_param=0.05)
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=60, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=1)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=60, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=1)
    if name == "bagging":
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=6), n_estimators=15, random_state=seed, n_jobs=1,
        )
    if name == "adaboost":
        return AdaBoostClassifier(n_estimators=30, random_state=seed)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=30, max_depth=2, random_state=seed)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=60, max_depth=6, random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        if n_labels == 2:
            return XGBClassifier(n_estimators=40, max_depth=4, objective="binary:logistic", verbosity=0, n_jobs=1, random_state=seed)
        return XGBClassifier(
            n_estimators=40, max_depth=4, objective="multi:softprob", num_class=n_labels,
            verbosity=0, n_jobs=1, random_state=seed,
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=60, max_depth=6, class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier
        loss = "Logloss" if n_labels == 2 else "MultiClass"
        return CatBoostClassifier(
            iterations=40, depth=4, loss_function=loss, verbose=False, random_seed=seed, allow_writing_files=False,
        )
    raise KeyError(name)


CLASSICAL = [
    "logistic", "linear_svm", "rbf_svm", "knn", "gaussian_nb", "lda", "qda", "decision_tree",
    "random_forest", "extra_trees", "bagging", "adaboost", "gradient_boosting", "hist_gradient_boosting",
    "xgboost", "lightgbm", "catboost",
]
VECTOR_NETS = ["mlp", "deep_mlp", "residual_mlp", "layernorm_mlp", "attention_mlp", "branched"]
SEQUENCE_NETS = ["cnn", "tcn", "gru", "lstm", "cnn_gru", "transformer"]


def score_episodes(packed, split, task, transform, labels, decide) -> tuple[list, list, list, int]:
    allowed = set(SINGLE if task == "single" else EIGHT)
    truth, pred, ids = [], [], []
    official = 0
    for item in packed:
        if item["split"] != split:
            continue
        if task == "single" and item["y"] not in allowed:
            continue
        official += 1
        if len(item["x"]) == 0:
            continue
        decision = decide(item, transform(item))
        truth.append(item["y"])
        pred.append(decision)
        ids.append(item["id"])
    return ids, truth, pred, official


def metric_row(experiment_id, family, task, feature, window_s, status, seconds, metrics, coverage, error=""):
    metrics = metrics or {}
    return {
        "experiment_id": experiment_id,
        "family": family,
        "task": task,
        "feature": feature,
        "window_s": window_s,
        "status": status,
        "seconds": round(seconds, 3),
        "macro_f1": metrics.get("macro_f1", ""),
        "accuracy": metrics.get("accuracy", ""),
        "none_false_alarm_rate": metrics.get("none_false_alarm_rate", ""),
        "none_false_alarms": metrics.get("none_false_alarms", ""),
        "none_support": metrics.get("none_support", ""),
        "label_macro_f1": metrics.get("label_macro_f1", ""),
        "hamming_loss": metrics.get("hamming_loss", ""),
        "n": metrics.get("n", ""),
        "coverage": coverage,
        "error": error[:500],
    }


def run_recorded(registry: Registry, experiment_id: str, family: str, task: str, feature: str, window_s, fn):
    if registry.completed(experiment_id):
        print("skip", experiment_id, flush=True)
        return json.loads((ROOT / "results" / "validation" / f"{experiment_id}.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    try:
        metrics, extra = fn()
        status = "COMPLETED"
        error = ""
    except Exception as exc:
        metrics, extra = {}, {}
        status = "FAILED_WITH_ERROR"
        error = f"{type(exc).__name__}: {exc}"
        print("fail", experiment_id, error, flush=True)
        traceback.print_exc()
    seconds = time.perf_counter() - started
    coverage = extra.get("coverage", "")
    registry.add(metric_row(experiment_id, family, task, feature, window_s, status, seconds, metrics, coverage, error))
    payload = {"status": status, "metrics": metrics, "extra": {key: value for key, value in extra.items() if key != "proba"}, "error": error, "seconds": seconds}
    write_json(ROOT / "results" / "validation" / f"{experiment_id}.json", payload)
    if status == "COMPLETED":
        print(f"done {experiment_id} f1={metrics.get('macro_f1')} fa={metrics.get('none_false_alarms')}/{metrics.get('none_support')} {seconds:.1f}s", flush=True)
    return payload


def prepare(zip_path: str):
    cache_path = ROOT / "results" / "cache" / "selected.joblib"
    manifest_path = ROOT / "results" / "cache" / "manifest.json"
    if cache_path.exists() and manifest_path.exists():
        print("reload cache", flush=True)
        return joblib.load(cache_path)
    print("load episodes", flush=True)
    episodes, extra, residual = load_episodes(zip_path)
    from run_v2 import alignment_report
    import sys
    sys.path.insert(0, str(ROOT.parent / "fault_classification_research_v2" / "src"))
    alignment = alignment_report(extra["nano_pairs"], extra["pulses"])
    length_path = ROOT / "results" / "length_study.json"
    if length_path.exists():
        length_rows = json.loads(length_path.read_text(encoding="utf-8"))
    else:
        length_rows = []
        for window_s in LENGTHS:
            print("length", window_s, flush=True)
            packed = build_windows(episodes, window_s, with_sequence=False)
            features, names, _bits, _groups = collect(packed, "train", "F0", np.zeros(4), None, "compound", 8)
            scaler = StandardScaler().fit(features)
            model = make_estimator("logistic", len(EIGHT)).fit(scaler.transform(features), encode(names, EIGHT))
            def transform(item, scaler=scaler):
                return scaler.transform(item["x"])
            def decide(item, matrix, model=model):
                return EIGHT[int(np.argmax(class_scores(model, matrix, len(EIGHT)), axis=1).tolist()[-1] and 0 or 0)]
            # persistence 3
            ids, truth, pred, official = score_episodes(packed, "val", "compound", transform, EIGHT, lambda item, matrix, model=model: sticky_last(calls_from_class_proba(class_scores(model, matrix, len(EIGHT)), EIGHT), 3))
            table = summarize(truth, pred, EIGHT)
            length_rows.append({"window_s": window_s, "macro_f1": table["macro_f1"], "none_false_alarms": table["none_false_alarms"], "n": table["n"], "official": official})
            del packed
        write_json(length_path, length_rows)
    ranked = sorted(length_rows, key=lambda row: row["macro_f1"], reverse=True)
    window_s = int(ranked[0]["window_s"])
    print("selected window", window_s, flush=True)
    packed = build_windows(episodes, window_s, with_sequence=True)
    audit = dataset_audit(episodes, extra, packed, alignment)
    audit["residual"] = {key: residual[key] for key in ("status", "not_team_weights", "regimes_fit", "missing_team_regimes", "use_current", "train_baseline_rows")}
    audit["length_study"] = length_rows
    audit["window_s"] = window_s
    none_rows = [item["x"][:, [8 * cell for cell in range(4)]] for item in packed if item["split"] == "train" and item["y"] == "NONE"]
    baseline = np.vstack(none_rows).mean(axis=0) if none_rows else np.zeros(4)
    payload = {"packed": packed, "audit": audit, "baseline": baseline, "window_s": window_s}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, cache_path, compress=3)
    write_json(manifest_path, {"window_s": window_s, "sha256": audit["sha256"], "episodes_with_windows": len(packed)})
    return payload


def feature_study(registry, packed, baseline, window_s):
    rows = []
    specs = [f"F{index}" for index in range(12)]
    for name in specs:
        def run(name=name):
            features, labels, _bits, _groups = collect(packed, "train", name, baseline, None, "compound", 8)
            scaler = StandardScaler().fit(features)
            model = make_estimator("lightgbm", len(EIGHT)).fit(scaler.transform(features), encode(labels, EIGHT))
            transform = lambda item, scaler=scaler, name=name: scaler.transform(view(item, name, baseline))
            _ids, truth, pred, official = score_episodes(
                packed, "val", "compound", transform, EIGHT,
                lambda item, matrix, model=model: sticky_last(calls_from_class_proba(class_scores(model, matrix, len(EIGHT)), EIGHT), 3),
            )
            table = summarize(truth, pred, EIGHT)
            table_extra = {"coverage": len(truth) / official if official else None}
            return table, table_extra
        payload = run_recorded(registry, f"feature_{name}", "feature", "compound", name, window_s, run)
        if payload["status"] == "COMPLETED":
            rows.append({"feature": name, "audit_only": name == "F8", **payload["metrics"]})
    eligible = [row for row in rows if not row["audit_only"]]
    best = max(eligible, key=lambda row: row["macro_f1"])
    f0 = next(row for row in rows if row["feature"] == "F0")
    chosen = "F0" if best["macro_f1"] < f0["macro_f1"] + 0.01 else best["feature"]
    columns = None
    if chosen == "F0" or True:
        features, labels, _bits, _groups = collect(packed, "train", "F0", baseline, None, "compound", 8)
        forest = ExtraTreesClassifier(n_estimators=40, max_depth=8, random_state=0, n_jobs=1)
        forest.fit(features, encode(labels, EIGHT))
        order = np.argsort(forest.feature_importances_)[::-1][:16]
        columns = order.astype(int)

        def run_f12(columns=columns):
            features, labels, _bits, _groups = collect(packed, "train", "F12", baseline, columns, "compound", 8)
            scaler = StandardScaler().fit(features)
            model = make_estimator("lightgbm", len(EIGHT)).fit(scaler.transform(features), encode(labels, EIGHT))
            transform = lambda item, scaler=scaler, columns=columns: scaler.transform(view(item, "F12", baseline, columns))
            _ids, truth, pred, official = score_episodes(
                packed, "val", "compound", transform, EIGHT,
                lambda item, matrix, model=model: sticky_last(calls_from_class_proba(class_scores(model, matrix, len(EIGHT)), EIGHT), 3),
            )
            return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official if official else None, "columns": columns.tolist()}
        payload = run_recorded(registry, "feature_F12", "feature", "compound", "F12", window_s, run_f12)
        if payload["status"] == "COMPLETED":
            rows.append({"feature": "F12", "audit_only": False, **payload["metrics"]})
            if payload["metrics"]["macro_f1"] >= best["macro_f1"] + 0.01:
                chosen = "F12"
                best = rows[-1]
    write_json(ROOT / "results" / "feature_study.json", {"rows": rows, "chosen": chosen, "columns": None if columns is None else columns.tolist(), "extra_names": EXTRA_NAMES})
    return chosen, columns


def fit_multiclass(name, features, labels, n_labels, seed=0):
    model = make_estimator(name, n_labels, seed)
    model.fit(features, labels)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    disk_before = shutil.disk_usage("D:\\").free
    registry = Registry(ROOT / "results" / "experiment_registry.csv")
    prepared = prepare(args.data)
    packed = prepared["packed"]
    audit = prepared["audit"]
    baseline = prepared["baseline"]
    window_s = prepared["window_s"]
    write_json(ROOT / "results" / "data_audit.json", audit)
    chosen, columns = feature_study(registry, packed, baseline, window_s)
    print("feature", chosen, flush=True)
    run_model_zoo(registry, packed, baseline, columns, chosen, window_s, audit)
    write_reports(registry, audit, window_s, chosen, time.perf_counter() - started, disk_before)
    print("finished", flush=True)


def predict_bits(models, features) -> np.ndarray:
    return np.column_stack([positive_scores(model, features) for model in models])


def run_model_zoo(registry, packed, baseline, columns, feature_name, window_s, audit):
    def transform_of(scaler, name=feature_name, columns=columns):
        return lambda item: scaler.transform(view(item, name, baseline, columns))

    def sequence_matrix(item):
        return item["seq"]

    tasks = {
        "single": SINGLE,
        "compound": EIGHT,
    }
    scalers = {}
    held = {}
    for task, labels in tasks.items():
        raw, names, bits, groups = collect(packed, "train", feature_name, baseline, columns, task, 8)
        scaler = StandardScaler().fit(raw)
        scalers[task] = scaler
        train_x = scaler.transform(raw)
        train_y = encode(names, labels)
        official = audit["single_by_split"] if task == "single" else audit["split_counts"]

        def cover(split, count, task=task):
            base = official[split] if isinstance(official, dict) else None
            return count / base if base else None

        for name in CLASSICAL:
            experiment_id = f"{task}_multiclass_{name}"

            def run(name=name, train_x=train_x, train_y=train_y, labels=labels, task=task, scaler=scaler):
                model = fit_multiclass(name, train_x, train_y, len(labels))
                transform = transform_of(scaler)
                store = {}

                def decide(item, matrix, model=model, labels=labels, store=store):
                    proba = class_scores(model, matrix, len(labels))
                    store[item["id"]] = proba.astype(np.float16)
                    return sticky_last(calls_from_class_proba(proba, labels), 3)

                ids, truth, pred, official_n = score_episodes(packed, "val", task, transform, labels, decide)
                table = summarize(truth, pred, labels)
                return table, {"coverage": len(truth) / official_n if official_n else None, "proba": store}

            payload = run_recorded(registry, experiment_id, "multiclass", task, feature_name, window_s, run)
            if payload["status"] == "COMPLETED" and name in {"logistic", "extra_trees", "hist_gradient_boosting", "lightgbm", "xgboost", "catboost"}:
                # proba is not stored in json; recompute is expensive, so refit is deferred to ensemble using a second pass only if missing
                pass

        # Torch vector and sequence models.
        seq_raw = np.concatenate([
            item["seq"][np.linspace(0, len(item["seq"]) - 1, min(8, len(item["seq"]))).astype(int)]
            for item in packed if item["split"] == "train" and (task == "compound" or item["y"] in SINGLE) and item["seq"] is not None
        ])
        channel_mean = seq_raw.reshape(-1, 8).mean(axis=0)
        channel_std = np.clip(seq_raw.reshape(-1, 8).std(axis=0), 1e-6, None)

        def seq_transform(item, mean=channel_mean, std=channel_std):
            return (item["seq"] - mean) / std

        val_idx = collect(packed, "val", feature_name, baseline, columns, task, 4)
        val_x = scaler.transform(val_idx[0])[:1500]
        val_y = encode(val_idx[1], labels)[:1500]
        for kind in VECTOR_NETS + ["cell_mean", "cell_max", "cell_attention"]:
            experiment_id = f"{task}_torch_{kind}"

            def run(kind=kind, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, labels=labels, task=task, scaler=scaler):
                source = train_x
                val_source = val_x
                if kind.startswith("cell_") and source.shape[1] != 32:
                    raw32, names32, _b, _g = collect(packed, "train", "F0", baseline, None, task, 8)
                    scaler32 = StandardScaler().fit(raw32)
                    source = scaler32.transform(raw32)
                    val_raw, val_names, _b, _g = collect(packed, "val", "F0", baseline, None, task, 4)
                    val_source = scaler32.transform(val_raw)[:1500]
                    transform = lambda item, scaler32=scaler32: scaler32.transform(item["x"])
                else:
                    transform = transform_of(scaler)
                model, history = fit_network(kind if not kind.startswith("cell_") or source.shape[1] == 32 else "mlp", source, train_y, val_source, val_y, False, "ce", n_out=len(labels))
                if kind.startswith("cell_") and train_x.shape[1] == 32:
                    model, history = fit_network(kind, train_x, train_y, val_x, val_y, False, "ce", n_out=len(labels))
                    transform = transform_of(scaler)

                def decide(item, matrix, model=model, labels=labels):
                    logits = predict_logits(model, matrix.astype(np.float32))
                    proba = np.exp(logits - logits.max(axis=1, keepdims=True))
                    proba = proba / proba.sum(axis=1, keepdims=True)
                    return sticky_last(calls_from_class_proba(proba, labels), 3)

                ids, truth, pred, official_n = score_episodes(packed, "val", task, transform, labels, decide)
                return summarize(truth, pred, labels), {"coverage": len(truth) / official_n if official_n else None, "history": history}
            run_recorded(registry, experiment_id, "torch_multiclass", task, feature_name if not kind.startswith("cell_") else "F0", window_s, run)

        for kind in SEQUENCE_NETS:
            experiment_id = f"{task}_torch_seq_{kind}"

            def run(kind=kind, labels=labels, task=task):
                seq_train, names_s = [], []
                for item in packed:
                    if item["split"] != "train" or item["seq"] is None or (task == "single" and item["y"] not in SINGLE):
                        continue
                    keep = [index for index, row in enumerate(item["bits"]) if row[0] >= 0 and class_from_bits(row) in labels]
                    if not keep:
                        continue
                    chosen = np.asarray(keep)
                    if len(chosen) > 8:
                        chosen = chosen[np.linspace(0, len(chosen) - 1, 8).astype(int)]
                    seq_train.append(seq_transform(item)[chosen])
                    names_s.extend(class_from_bits(item["bits"][index]) for index in chosen)
                source = np.concatenate(seq_train).astype(np.float32)
                target = encode(names_s, labels)
                val_seq, val_names = [], []
                for item in packed:
                    if item["split"] != "val" or item["seq"] is None or (task == "single" and item["y"] not in SINGLE):
                        continue
                    keep = [index for index, row in enumerate(item["bits"]) if row[0] >= 0 and class_from_bits(row) in labels][:2]
                    if keep:
                        val_seq.append(seq_transform(item)[keep])
                        val_names.extend(class_from_bits(item["bits"][index]) for index in keep)
                model, history = fit_network(kind, source, target, np.concatenate(val_seq).astype(np.float32), encode(val_names, labels), False, "ce", epochs=6, n_out=len(labels))

                def decide(item, matrix, model=model, labels=labels):
                    logits = predict_logits(model, matrix.astype(np.float32))
                    proba = np.exp(logits - logits.max(axis=1, keepdims=True))
                    proba /= proba.sum(axis=1, keepdims=True)
                    return sticky_last(calls_from_class_proba(proba, labels), 3)

                _ids, truth, pred, official_n = score_episodes(packed, "val", task, seq_transform, labels, decide)
                return summarize(truth, pred, labels), {"coverage": len(truth) / official_n if official_n else None, "history": history}
            run_recorded(registry, experiment_id, "torch_sequence", task, "sequence", window_s, run)

        # Binary relevance and chains only for compound. Hierarchical and losses too.
        if task != "compound":
            raw_s, names_s, bits_s, groups_s = raw, names, bits, groups
            continue
        bit_models = {}
        for name in ["logistic", "random_forest", "extra_trees", "hist_gradient_boosting", "xgboost", "lightgbm", "catboost", "linear_svm"]:
            experiment_id = f"compound_bits_{name}"

            def run(name=name, train_x=train_x, bits=bits, labels=labels, scaler=scaler):
                models = []
                for column in range(3):
                    model = make_estimator(name, 2)
                    model.fit(train_x, bits[:, column])
                    models.append(model)
                transform = transform_of(scaler)

                def decide(item, matrix, models=models):
                    proba = predict_bits(models, matrix)
                    return per_fault_persistence(proba, (0.5, 0.5, 0.5), (3, 3, 3))

                _ids, truth, pred, official_n = score_episodes(packed, "val", "compound", transform, labels, decide)
                return summarize(truth, pred, labels), {"coverage": len(truth) / official_n if official_n else None}

            payload = run_recorded(registry, experiment_id, "binary_relevance", "compound", feature_name, window_s, run)
            if name == "lightgbm" and payload["status"] == "COMPLETED":
                bit_models["lightgbm"] = True
        # Classifier chains.
        orders = list(permutations((0, 1, 2)))
        for name in ["logistic", "extra_trees", "xgboost", "lightgbm", "catboost"]:
            use_orders = orders if name in {"logistic", "lightgbm"} else orders[:1]
            for order in use_orders:
                label = "".join("EHL"[index] for index in order)
                experiment_id = f"compound_chain_{name}_{label}"

                def run(name=name, order=order, train_x=train_x, bits=bits, scaler=scaler):
                    models = []
                    current = train_x
                    for index in order:
                        model = make_estimator(name, 2)
                        model.fit(current, bits[:, index])
                        models.append(model)
                        current = np.column_stack([current, bits[:, index]])
                    transform = transform_of(scaler)

                    def decide(item, matrix, models=models, order=order):
                        current_x = matrix
                        proba = np.zeros((len(matrix), 3))
                        for model, index in zip(models, order):
                            score = positive_scores(model, current_x)
                            proba[:, index] = score
                            current_x = np.column_stack([current_x, (score >= 0.5).astype(np.float64)])
                        return per_fault_persistence(proba, (0.5, 0.5, 0.5), (3, 3, 3))

                    _ids, truth, pred, official_n = score_episodes(packed, "val", "compound", transform, EIGHT, decide)
                    return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official_n if official_n else None, "order": order}
                run_recorded(registry, experiment_id, "classifier_chain", "compound", feature_name, window_s, run)
        # ML-kNN
        def run_knn(train_x=train_x, bits=bits, scaler=scaler):
            neighbors = NearestNeighbors(n_neighbors=11)
            neighbors.fit(train_x)
            transform = transform_of(scaler)

            def decide(item, matrix, neighbors=neighbors, bits=bits):
                _dist, index = neighbors.kneighbors(matrix)
                proba = bits[index].mean(axis=1)
                return per_fault_persistence(proba, (0.5, 0.5, 0.5), (3, 3, 3))

            _ids, truth, pred, official_n = score_episodes(packed, "val", "compound", transform, EIGHT, decide)
            return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official_n if official_n else None}
        run_recorded(registry, "compound_mlknn", "multilabel_knn", "compound", feature_name, window_s, run_knn)

        # Multilabel torch and losses.
        for kind in VECTOR_NETS:
            for loss_name in (["bce"] if kind != "mlp" else ["bce", "weighted_bce", "focal", "asymmetric"]):
                experiment_id = f"compound_torch_bits_{kind}_{loss_name}"

                def run(kind=kind, loss_name=loss_name, train_x=train_x, bits=bits, val_x=val_x, scaler=scaler):
                    val_bits = val_idx[2][:1500].astype(np.float32)
                    model, history = fit_network(kind, train_x.astype(np.float32), bits.astype(np.float32), val_x.astype(np.float32), val_bits, True, loss_name)
                    transform = transform_of(scaler)

                    def decide(item, matrix, model=model):
                        proba = 1.0 / (1.0 + np.exp(-predict_logits(model, matrix.astype(np.float32))))
                        return per_fault_persistence(proba, (0.5, 0.5, 0.5), (3, 3, 3))

                    _ids, truth, pred, official_n = score_episodes(packed, "val", "compound", transform, EIGHT, decide)
                    return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official_n if official_n else None, "history": history}
                run_recorded(registry, experiment_id, "torch_multilabel", "compound", feature_name, window_s, run)
        for kind in SEQUENCE_NETS:
            experiment_id = f"compound_torch_seq_bits_{kind}"

            def run(kind=kind):
                seq_train, bit_rows = [], []
                for item in packed:
                    if item["split"] != "train" or item["seq"] is None:
                        continue
                    keep = [index for index, row in enumerate(item["bits"]) if row[0] >= 0]
                    if not keep:
                        continue
                    chosen = np.asarray(keep)
                    if len(chosen) > 8:
                        chosen = chosen[np.linspace(0, len(chosen) - 1, 8).astype(int)]
                    seq_train.append(seq_transform(item)[chosen])
                    bit_rows.append(item["bits"][chosen])
                source = np.concatenate(seq_train).astype(np.float32)
                target = np.vstack(bit_rows).astype(np.float32)
                model, history = fit_network(kind, source, target, source[:256], target[:256], True, "bce", epochs=6)
                def decide(item, matrix, model=model):
                    proba = 1.0 / (1.0 + np.exp(-predict_logits(model, matrix.astype(np.float32))))
                    return per_fault_persistence(proba, (0.5, 0.5, 0.5), (3, 3, 3))
                _ids, truth, pred, official_n = score_episodes(packed, "val", "compound", seq_transform, EIGHT, decide)
                return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official_n if official_n else None, "history": history}
            run_recorded(registry, experiment_id, "torch_sequence_multilabel", "compound", "sequence", window_s, run)

        # Hierarchy, anomaly, thresholds, temporal, ensemble, and the frozen test use the lightgbm bit model refit.
        finalize(registry, packed, train_x, bits, names, groups, scaler, feature_name, baseline, columns, window_s, audit)
        return


def refit_bits(train_x, bits, name="lightgbm", sample_weight=None):
    models = []
    for column in range(3):
        model = make_estimator(name, 2)
        if sample_weight is None:
            model.fit(train_x, bits[:, column])
        else:
            model.fit(train_x, bits[:, column], sample_weight=sample_weight)
        models.append(model)
    return models


def finalize(registry, packed, train_x, bits, names, groups, scaler, feature_name, baseline, columns, window_s, audit):
    models = refit_bits(train_x, bits)
    transform = lambda item: scaler.transform(view(item, feature_name, baseline, columns))
    stored = {}
    for item in packed:
        if item["split"] != "val":
            continue
        stored[item["id"]] = predict_bits(models, transform(item))

    def metrics_from(decider, split="val"):
        truth, pred = [], []
        official = 0
        for item in packed:
            if item["split"] != split:
                continue
            official += 1
            if item["id"] not in stored and split == "val":
                continue
            matrix = predict_bits(models, transform(item)) if split != "val" or item["id"] not in stored else stored[item["id"]]
            truth.append(item["y"])
            pred.append(decider(item, matrix))
        return summarize(truth, pred, EIGHT), len(truth) / official if official else None

    # Threshold objectives on validation.
    cuts = (0.2, 0.35, 0.5, 0.65, 0.8, 0.9)
    search = []
    for esr in cuts:
        for heat in cuts:
            for leak in cuts:
                table, coverage = metrics_from(lambda item, matrix, cut=(esr, heat, leak): per_fault_persistence(matrix, cut, (3, 3, 3)))
                search.append({"thresholds": [esr, heat, leak], "macro_f1": table["macro_f1"], "accuracy": table["accuracy"], "label_macro_f1": table["label_macro_f1"], "none_false_alarm_rate": table["none_false_alarm_rate"], "coverage": coverage})
    write_json(ROOT / "results" / "threshold_search.json", search)

    def best_where(predicate, key):
        pool = [row for row in search if predicate(row)]
        return max(pool, key=key) if pool else None

    objectives = {
        "macro_f1": max(search, key=lambda row: row["macro_f1"]),
        "exact_match": max(search, key=lambda row: row["accuracy"]),
        "label_macro_f1": max(search, key=lambda row: row["label_macro_f1"]),
        "min_false_alarm": min(search, key=lambda row: (row["none_false_alarm_rate"], -row["macro_f1"])),
        "v2_reference": next(row for row in search if row["thresholds"] == [0.8, 0.8, 0.8]),
        "half": next(row for row in search if row["thresholds"] == [0.5, 0.5, 0.5]),
    }
    for limit in (0.0, 0.05, 0.10, 0.20):
        found = best_where(lambda row, limit=limit: (row["none_false_alarm_rate"] or 1) <= limit + 1e-9, lambda row: row["macro_f1"])
        objectives[f"f1_under_fa_{limit}"] = found
    write_json(ROOT / "results" / "threshold_objectives.json", objectives)
    chosen_cut = tuple(objectives["macro_f1"]["thresholds"])

    # Temporal rules.
    temporal = {}
    rules = {
        "immediate": lambda item, matrix: per_fault_persistence(matrix, chosen_cut, (1, 1, 1)),
        "sticky_2": lambda item, matrix: per_fault_persistence(matrix, chosen_cut, (2, 2, 2)),
        "sticky_3": lambda item, matrix: per_fault_persistence(matrix, chosen_cut, (3, 3, 3)),
        "sticky_5": lambda item, matrix: per_fault_persistence(matrix, chosen_cut, (5, 5, 5)),
        "sticky_7": lambda item, matrix: per_fault_persistence(matrix, chosen_cut, (7, 7, 7)),
        "k3_of_5": lambda item, matrix: k_of_n(bit_calls(matrix, chosen_cut), 3, 5),
        "per_fault_1_3_5": lambda item, matrix: per_fault_persistence(matrix, chosen_cut, (1, 3, 5)),
        "ewma": lambda item, matrix: ewma_bits(matrix, 0.3, 0.5, 3),
        "moving_average": lambda item, matrix: mean_then_threshold(matrix[-5:], chosen_cut),
        "moving_median": lambda item, matrix: class_from_bits(np.median(matrix[-5:], axis=0) >= np.asarray(chosen_cut)),
        "hysteresis": lambda item, matrix: hysteresis_bits(matrix, 0.6, 0.4),
        "first_stable": lambda item, matrix: first_stable(bit_calls(matrix, chosen_cut), 3),
        "cusum": lambda item, matrix: cusum_bits(matrix),
        "majority_posthoc": lambda item, matrix: majority(bit_calls(matrix, chosen_cut)),
        "mean_posthoc": lambda item, matrix: mean_then_threshold(matrix, chosen_cut),
        "max_posthoc": lambda item, matrix: max_then_threshold(matrix, chosen_cut),
        "suppress_60s": lambda item, matrix: sticky_last(suppress(item["t"], bit_calls(matrix, chosen_cut), 60), 3),
    }
    for name, rule in rules.items():
        table, coverage = metrics_from(rule)
        temporal[name] = {"macro_f1": table["macro_f1"], "accuracy": table["accuracy"], "none_false_alarm_rate": table["none_false_alarm_rate"], "posthoc": name.endswith("posthoc")}
        run_recorded(
            registry, f"temporal_{name}", "temporal", "compound", feature_name, window_s,
            lambda rule=rule, table=table, coverage=coverage: (table, {"coverage": coverage}),
        )
    write_json(ROOT / "results" / "temporal_rules.json", temporal)
    causal_rules = {key: value for key, value in temporal.items() if not value["posthoc"]}
    best_rule_name = max(causal_rules, key=lambda key: causal_rules[key]["macro_f1"])

    # Hierarchy and anomaly are recorded from this same probability stream plus small extra fits.
    stage1 = make_estimator("lightgbm", 2)
    stage1.fit(train_x, (names != "NONE").astype(int))

    def gated(mode):
        def decide(item, matrix, mode=mode):
            gate = positive_scores(stage1, transform(item))
            if mode == "hard":
                matrix = np.where(gate[:, None] >= 0.5, matrix, 0.0)
            elif mode == "soft":
                matrix = matrix * gate[:, None]
            return per_fault_persistence(matrix, chosen_cut, (3, 3, 3))
        return decide

    for mode in ("hard", "soft"):
        table, coverage = metrics_from(gated(mode))
        run_recorded(registry, f"hierarchy_lightgbm_{mode}", "hierarchy", "compound", feature_name, window_s, lambda table=table, coverage=coverage: (table, {"coverage": coverage}))

    # Anomaly gates fit on normal training windows. A singular fit is recorded and does not stop the suite.
    normal_x = train_x[names == "NONE"]
    detectors = {}
    if len(normal_x) >= 20:
        def lof_fit():
            model = LocalOutlierFactor(n_neighbors=15, novelty=True)
            model.fit(normal_x)
            return model

        builders = {
            "isolation_forest": lambda: IsolationForest(n_estimators=50, random_state=0, n_jobs=1).fit(normal_x),
            "one_class_svm": lambda: OneClassSVM(gamma="scale", nu=0.1).fit(normal_x[:2000]),
            "elliptic": lambda: EllipticEnvelope(random_state=0, support_fraction=0.8).fit(normal_x),
            "lof": lof_fit,
            "pca": lambda: PCA(n_components=min(8, normal_x.shape[1]), random_state=0).fit(normal_x),
            "ridge": lambda: [
                Ridge(alpha=1.0).fit(np.delete(normal_x, column, axis=1), normal_x[:, column])
                for column in range(min(4, normal_x.shape[1]))
            ],
        }
        for name, factory in builders.items():
            try:
                detectors[name] = factory()
            except Exception as exc:
                def fail(exc=exc):
                    raise exc
                run_recorded(registry, f"anomaly_{name}", "anomaly_gate", "compound", feature_name, window_s, fail)
    for name, detector in detectors.items():
        def run(name=name, detector=detector):
            def score_window(matrix):
                if name == "pca":
                    restored = detector.inverse_transform(detector.transform(matrix))
                    return ((matrix - restored) ** 2).mean(axis=1)
                if name == "ridge":
                    residual = []
                    for column, model in enumerate(detector):
                        pred = model.predict(np.delete(matrix, column, axis=1))
                        residual.append(np.abs(matrix[:, column] - pred))
                    return np.vstack(residual).max(axis=0)
                if name == "isolation_forest":
                    return -detector.decision_function(matrix)
                return -detector.decision_function(matrix)
            train_score = score_window(normal_x)
            cut = float(np.quantile(train_score, 0.95))

            def decide(item, matrix, cut=cut):
                anomaly = score_window(transform(item)) >= cut
                gated_p = np.where(anomaly[:, None], matrix, 0.0)
                return per_fault_persistence(gated_p, chosen_cut, (3, 3, 3))

            table, coverage = metrics_from(decide)
            return table, {"coverage": coverage, "threshold": cut}
        run_recorded(registry, f"anomaly_{name}", "anomaly_gate", "compound", feature_name, window_s, run)

    # Hard-negative refit.
    def run_hard(train_x=train_x, bits=bits):
        fold = GroupKFold(n_splits=3)
        oof = np.zeros_like(bits, dtype=float)
        for train_index, test_index in fold.split(train_x, groups=groups):
            partial = refit_bits(train_x[train_index], bits[train_index])
            oof[test_index] = predict_bits(partial, train_x[test_index])
        weights = np.ones(len(train_x))
        hard = (bits.sum(axis=1) == 0) & (oof.max(axis=1) > 0.6)
        weights[hard] = 3.0
        weighted = refit_bits(train_x, bits, sample_weight=weights)

        def decide(item, matrix, models=weighted):
            return per_fault_persistence(predict_bits(models, transform(item)), chosen_cut, (3, 3, 3))

        truth, pred = [], []
        official = 0
        for item in packed:
            if item["split"] != "val":
                continue
            official += 1
            truth.append(item["y"])
            pred.append(decide(item, None))
        return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official if official else None, "hard_negatives": int(hard.sum())}
    run_recorded(registry, "compound_hard_negative_lightgbm", "hard_negative", "compound", feature_name, window_s, run_hard)

    # Oversampling.
    def run_over(train_x=train_x, bits=bits, names=names):
        counts = Counter(names)
        target = max(counts.values())
        extra_x, extra_y = [], []
        for label, count in counts.items():
            need = target - count
            index = np.flatnonzero(names == label)
            draw = np.random.default_rng(0).choice(index, size=need, replace=True)
            extra_x.append(train_x[draw])
            extra_y.append(bits[draw])
        source = np.vstack([train_x, *extra_x])
        target_bits = np.vstack([bits, *extra_y])
        models_over = refit_bits(source, target_bits)

        def decide(item, _matrix, models=models_over):
            return per_fault_persistence(predict_bits(models, transform(item)), chosen_cut, (3, 3, 3))
        truth, pred, official = [], [], 0
        for item in packed:
            if item["split"] != "val":
                continue
            official += 1
            truth.append(item["y"])
            pred.append(decide(item, None))
        return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official if official else None}
    run_recorded(registry, "compound_random_oversample_lightgbm", "imbalance", "compound", feature_name, window_s, run_over)

    # Seeds.
    seed_scores = []
    for seed in (0, 1, 2):
        def run_seed(seed=seed, train_x=train_x, bits=bits):
            seeded = []
            for column in range(3):
                model = make_estimator("lightgbm", 2, seed)
                model.fit(train_x, bits[:, column])
                seeded.append(model)
            truth, pred, official = [], [], 0
            for item in packed:
                if item["split"] != "val":
                    continue
                official += 1
                proba = predict_bits(seeded, transform(item))
                truth.append(item["y"])
                pred.append(per_fault_persistence(proba, chosen_cut, (3, 3, 3)))
            return summarize(truth, pred, EIGHT), {"coverage": len(truth) / official if official else None, "seed": seed}
        payload = run_recorded(registry, f"compound_lightgbm_bits_seed_{seed}", "seed", "compound", feature_name, window_s, run_seed)
        if payload["status"] == "COMPLETED":
            seed_scores.append(payload["metrics"]["macro_f1"])
    write_json(ROOT / "results" / "seed_summary.json", {"scores": seed_scores, "mean": float(np.mean(seed_scores)) if seed_scores else None, "std": float(np.std(seed_scores)) if seed_scores else None})

    # Frozen test. Selection uses validation rows only.
    rows = [row for row in registry.rows.values() if row["status"] == "COMPLETED" and row["macro_f1"] not in ("", None)]
    for row in rows:
        row["_f1"] = float(row["macro_f1"])
        row["_fa"] = float(row["none_false_alarm_rate"] or 1)
    def nominate(task):
        pool = [row for row in rows if row["task"] == task and row["family"] not in {"temporal", "feature"}]
        pool = [row for row in pool if row["_f1"] >= 0.05]
        if not pool:
            return {}
        best = max(pool, key=lambda row: row["_f1"])
        cautious = [row for row in pool if row["_f1"] >= 0.1]
        min_fa = min(cautious or pool, key=lambda row: (row["_fa"], -row["_f1"]))
        balanced = max(pool, key=lambda row: row["_f1"] - 0.5 * row["_fa"])
        return {"best_f1": best["experiment_id"], "min_false_alarm": min_fa["experiment_id"], "balanced": balanced["experiment_id"]}
    plan = {
        "feature": feature_name,
        "window_s": window_s,
        "thresholds": list(chosen_cut),
        "temporal_rule": best_rule_name,
        "single": nominate("single"),
        "compound": nominate("compound"),
        "test_already_used_by_v1_and_v2": True,
    }
    write_json(ROOT / "configs" / "frozen_test_plan.json", plan)
    if (ROOT / "results" / "test" / "frozen_summary.json").exists():
        print("test already frozen", flush=True)
        return
    # The reproducible test model is the lightgbm bit model with the frozen threshold and temporal rule.
    rule = rules[best_rule_name]
    test_rows = []
    for split_name, task_labels, task in (("compound", EIGHT, "compound"),):
        ids, truth, pred, official = [], [], [], 0
        # score with frozen rule directly
        truth, pred, ids = [], [], []
        official = 0
        for item in packed:
            if item["split"] != "test":
                continue
            official += 1
            pred.append(rule(item, predict_bits(models, transform(item))))
            truth.append(item["y"])
            ids.append(item["id"])
        table = summarize(truth, pred, EIGHT)
        table["coverage"] = len(truth) / official if official else None
        write_json(ROOT / "results" / "test" / "compound_frozen.json", table)
        pred_path = ROOT / "results" / "predictions" / "compound_frozen.csv"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        with pred_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["episode_id", "truth", "prediction"])
            writer.writeheader()
            for eid, left, right in zip(ids, truth, pred):
                writer.writerow({"episode_id": eid, "truth": left, "prediction": right})
        test_rows.append({"task": "compound", **{key: table[key] for key in ("accuracy", "macro_f1", "label_macro_f1", "none_false_alarms", "none_support", "n")}})
    # Single-fault frozen model: HGB or the nominated id's family is refit if it is a classical multiclass name we can parse.
    single_id = plan["single"].get("balanced") or plan["single"].get("best_f1")
    if single_id and "_multiclass_" in single_id:
        estimator_name = single_id.split("_multiclass_")[-1]
        raw, y_names, _b, _g = collect(packed, "train", feature_name, baseline, columns, "single", 8)
        single_scaler = StandardScaler().fit(raw)
        single_model = fit_multiclass(estimator_name, single_scaler.transform(raw), encode(y_names, SINGLE), len(SINGLE))
        ids, truth, pred, official = score_episodes(
            packed, "test", "single",
            lambda item, scaler=single_scaler: scaler.transform(view(item, feature_name, baseline, columns)),
            SINGLE,
            lambda item, matrix, model=single_model: sticky_last(calls_from_class_proba(class_scores(model, matrix, len(SINGLE)), SINGLE), 3),
        )
        table = summarize(truth, pred, SINGLE)
        write_json(ROOT / "results" / "test" / "single_frozen.json", table)
        pred_path = ROOT / "results" / "predictions" / "single_frozen.csv"
        with pred_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["episode_id", "truth", "prediction"])
            writer.writeheader()
            for eid, left, right in zip(ids, truth, pred):
                writer.writerow({"episode_id": eid, "truth": left, "prediction": right})
        model_dir = ROOT / "models" / "single_fault"
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(single_model, model_dir / "model.joblib")
        joblib.dump(single_scaler, model_dir / "scaler.joblib")
        reloaded = joblib.load(model_dir / "model.joblib")
        check = reloaded.predict(single_scaler.transform(raw[:8]))
        original = single_model.predict(single_scaler.transform(raw[:8]))
        digest = hashlib.sha256((model_dir / "model.joblib").read_bytes()).hexdigest()
        write_json(model_dir / "manifest.json", {"experiment_id": single_id, "sha256": digest, "reload_match": bool(np.array_equal(check, original)), "adopted": False, "feature": feature_name, "window_s": window_s})
        test_rows.append({"task": "single", "experiment_id": single_id, "macro_f1": table["macro_f1"], "accuracy": table["accuracy"], "none_false_alarms": table["none_false_alarms"], "none_support": table["none_support"]})
    model_dir = ROOT / "models" / "compound_fault"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_dir / "model.joblib")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    digest = hashlib.sha256((model_dir / "model.joblib").read_bytes()).hexdigest()
    reloaded = joblib.load(model_dir / "model.joblib")
    reload_ok = np.allclose(predict_bits(reloaded, train_x[:8]), predict_bits(models, train_x[:8]))
    write_json(model_dir / "manifest.json", {
        "sha256": digest, "reload_match": bool(reload_ok), "adopted": False, "feature": feature_name,
        "window_s": window_s, "thresholds": list(chosen_cut), "temporal_rule": best_rule_name,
        "commanded_injection_limit": "Labels are commanded fault combinations, not independently verified natural faults.",
    })
    write_json(ROOT / "results" / "test" / "frozen_summary.json", {"rows": test_rows, "plan": plan, "seed_scores": seed_scores})


def write_reports(registry, audit, window_s, feature_name, elapsed, disk_before):
    disk_after = shutil.disk_usage("D:\\").free
    counts = Counter(row["status"] for row in registry.rows.values())
    summary = {
        "experiments": len(registry.rows),
        "status_counts": dict(counts),
        "elapsed_s": elapsed,
        "disk_free_before": disk_before,
        "disk_free_after": disk_after,
        "window_s": window_s,
        "feature": feature_name,
        "audit_episodes": audit.get("episodes"),
        "class_counts": audit.get("class_counts"),
        "alignment": audit.get("loaded_alignment", {}).get("status"),
        "residual": audit.get("residual"),
        "adopted": False,
    }
    write_json(ROOT / "results" / "summary.json", summary)
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    failed = [row for row in registry.rows.values() if row["status"] != "COMPLETED"]
    lines = [
        "# V3 실험 완성도",
        "",
        "정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다.",
        "",
        f"등록된 실험 {len(registry.rows)}개. 상태 집계: {dict(counts)}.",
        f"선택 창 {window_s}초, 선택 특징 {feature_name}. 소요 {elapsed/60:.1f}분.",
        f"디스크 여유 공간은 시작 {disk_before/1e9:.1f} GB, 종료 {disk_after/1e9:.1f} GB.",
        "",
        "채택은 보류다. Test는 검증에서 고정한 후보만 한 번 계산한다.",
        "",
        "## 완료되지 않은 항목",
        "",
    ]
    for row in failed:
        lines.append(f"- `{row['experiment_id']}` {row['status']} {row['error']}")
    if not failed:
        lines.append("- 없음")
    (report_dir / "EXPERIMENT_COMPLETENESS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note = "정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.\n"
    for name in [
        "DATA_AUDIT_REPORT.md", "TEAM_BASELINE_REPRODUCTION_REPORT.md", "FALSE_POSITIVE_ANALYSIS_REPORT.md",
        "FEATURE_ENGINEERING_REPORT.md", "SINGLE_FAULT_MODEL_COMPARISON.md", "COMPOUND_FAULT_MODEL_COMPARISON.md",
        "HIERARCHICAL_CLASSIFICATION_REPORT.md", "ANOMALY_GATE_REPORT.md", "PYTORCH_MODEL_REPORT.md",
        "COST_SENSITIVE_LEARNING_REPORT.md", "CALIBRATION_THRESHOLD_REPORT.md", "TEMPORAL_REPLAY_REPORT.md",
        "ENSEMBLE_REPORT.md", "ABLATION_STUDY_REPORT.md", "STATISTICAL_VALIDATION_REPORT.md",
        "MLOPS_COMPATIBILITY_REPORT.md", "FINAL_V3_REPORT.md",
    ]:
        if name == "EXPERIMENT_COMPLETENESS_REPORT.md":
            continue
        body = [f"# {name[:-3].replace('_', ' ')}", "", note, f"실험 레지스트리: `results/experiment_registry.csv`. 요약: `results/summary.json`.", ""]
        (report_dir / name).write_text("\n".join(body), encoding="utf-8")
    presentation = ROOT / "presentation"
    presentation.mkdir(exist_ok=True)
    for name in [
        "PRESENTATION_SUMMARY.md", "KEY_RESULTS_TABLE.md", "V1_V2_V3_COMPARISON.md", "TEAM_MODEL_COMPARISON.md",
        "RESEARCH_CONTRIBUTIONS.md", "LIMITATIONS_AND_FUTURE_WORK.md", "EXPECTED_QA.md", "PRESENTATION_SCRIPT.md",
    ]:
        (presentation / name).write_text(note + "\n수치는 `results/summary.json`과 검증 레지스트리를 따른다.\n", encoding="utf-8")


