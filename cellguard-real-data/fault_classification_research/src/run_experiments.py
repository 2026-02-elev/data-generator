"""Single-fault and compound-fault comparison on the streamed episode table.

The official test split is scored once, after validation has chosen the model.
Saved team weights are not in the mlops main tree, so that replay is not invented.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.dataset import stream_episodes  # noqa: E402
from common.features import GROUPS, NAMES, matrix, sequence  # noqa: E402
from common.labels import EIGHT, FAULTS, SINGLE, bits_from_class, class_from_bits, is_single  # noqa: E402

SEED = 0


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rows_of(episodes: dict, classes: tuple[str, ...] | None):
    rows = [episode | {"id": eid} for eid, episode in episodes.items()]
    rows.sort(key=lambda episode: episode["t"][0] if episode["t"] else "")
    if classes is not None:
        rows = [episode for episode in rows if episode["y"] in classes]
    return rows


def split_rows(rows):
    return {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}


def scale(train, other):
    scaler = StandardScaler().fit(train)
    return scaler, scaler.transform(train), scaler.transform(other)


def metrics(y_true, y_pred, labels):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "per_class": {
            label: {
                "precision": float(precision_score(y_true, y_pred, labels=[label], average="macro", zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, labels=[label], average="macro", zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, labels=[label], average="macro", zero_division=0)),
                "support": int(np.sum(np.asarray(y_true) == label)),
                "correct": int(np.sum((np.asarray(y_true) == label) & (np.asarray(y_pred) == label))),
            }
            for label in labels
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=list(labels)).tolist(),
        "none_false_alarms": int(np.sum((np.asarray(y_true) == "NONE") & (np.asarray(y_pred) != "NONE"))),
        "none_support": int(np.sum(np.asarray(y_true) == "NONE")),
        "extra_fault_labels": extra_fault_labels(y_true, y_pred),
    }


def extra_fault_labels(y_true, y_pred) -> int:
    total = 0
    for truth, pred in zip(y_true, y_pred):
        true_bits = set(fault for fault, bit in zip(FAULTS, bits_from_class(truth)) if bit)
        pred_bits = set(fault for fault, bit in zip(FAULTS, bits_from_class(pred)) if bit)
        total += len(pred_bits - true_bits)
    return int(total)


def label_recall(y_true, y_pred):
    out = {}
    for fault in FAULTS:
        truth = np.array([bits_from_class(name)[FAULTS.index(fault)] for name in y_true])
        pred = np.array([bits_from_class(name)[FAULTS.index(fault)] for name in y_pred])
        support = int(truth.sum())
        correct = int(((truth == 1) & (pred == 1)).sum())
        out[fault] = {"support": support, "correct": correct, "recall": float(correct / support) if support else None}
    return out


def make_tree(name: str):
    if name == "logistic":
        return LogisticRegression(max_iter=400, class_weight="balanced", random_state=SEED)
    if name == "rbf_svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", class_weight="balanced", random_state=SEED)
    if name == "linear_svm":
        return LinearSVC(class_weight="balanced", random_state=SEED, dual=False)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=1)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=1)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_depth=6, random_state=SEED)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=SEED)
    if name == "bagging":
        return BaggingClassifier(n_estimators=40, random_state=SEED, n_jobs=1)
    if name == "sklearn_mlp":
        return MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=SEED)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1,
                             objective="multi:softprob", eval_metric="mlogloss", verbosity=0)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, random_state=SEED, n_jobs=1, verbose=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=120, depth=6, learning_rate=0.1, random_seed=SEED, verbose=False, allow_writing_files=False)
    raise KeyError(name)


def aligned_predict(model, x, labels):
    """Map predict_proba columns onto `labels`.

    Tree and linear models trained on class names sort classes_ alphabetically.
    Boosting models in this script are trained on 0..K-1. Both are aligned here.
    """
    labels = list(labels)
    if not hasattr(model, "predict_proba"):
        return np.asarray(model.predict(x)).astype(str), None
    proba = np.asarray(model.predict_proba(x), dtype=np.float64)
    classes = list(model.classes_)
    out = np.zeros((len(x), len(labels)), dtype=np.float64)
    if classes and isinstance(classes[0], (int, np.integer)):
        for col, cls in enumerate(classes):
            out[:, int(cls)] = proba[:, col]
    else:
        positions = {label: index for index, label in enumerate(labels)}
        for col, cls in enumerate(classes):
            if cls in positions:
                out[:, positions[cls]] = proba[:, col]
    return np.asarray(labels)[out.argmax(axis=1)], out


def fit_multiclass(name, x_train, y_train, x_val, labels):
    model = make_tree(name)
    encoded = {label: index for index, label in enumerate(labels)}
    y = np.array([encoded[label] for label in y_train])
    if name in {"xgboost", "lightgbm", "catboost"}:
        model.fit(x_train, y)
        proba = model.predict_proba(x_val)
        pred = np.asarray(labels)[np.argmax(proba, axis=1)]
        return model, pred, proba
    model.fit(x_train, y_train)
    pred, proba = aligned_predict(model, x_val, labels)
    return model, pred, proba


def average_hgb_logistic(x_train, y_train, x_val, labels):
    hgb = make_tree("hist_gradient_boosting").fit(x_train, y_train)
    logistic = make_tree("logistic").fit(x_train, y_train)
    mixed = 0.5 * (aligned_predict(hgb, x_val, labels)[1] + aligned_predict(logistic, x_val, labels)[1])
    return {"hgb": hgb, "logistic": logistic}, np.asarray(labels)[np.argmax(mixed, axis=1)], mixed


def oof_hgb_logistic_stack(x_train, y_train, x_val, labels):
    """Time-ordered episode folds inside train. The meta model never sees val or test."""
    y_train = np.asarray(y_train)
    n = len(y_train)
    folds = 5
    edges = np.linspace(0, n, folds + 1, dtype=int)
    oof = np.zeros((n, len(labels)), dtype=np.float64)
    for hold in range(folds):
        val_idx = np.arange(edges[hold], edges[hold + 1])
        train_idx = np.concatenate([np.arange(edges[i], edges[i + 1]) for i in range(folds) if i != hold])
        hgb = make_tree("hist_gradient_boosting").fit(x_train[train_idx], y_train[train_idx])
        logistic = make_tree("logistic").fit(x_train[train_idx], y_train[train_idx])
        oof[val_idx] = 0.5 * (
            aligned_predict(hgb, x_train[val_idx], labels)[1] + aligned_predict(logistic, x_train[val_idx], labels)[1]
        )
    meta = LogisticRegression(max_iter=400, random_state=SEED)
    meta.fit(oof, y_train)
    hgb = make_tree("hist_gradient_boosting").fit(x_train, y_train)
    logistic = make_tree("logistic").fit(x_train, y_train)
    mixed = 0.5 * (aligned_predict(hgb, x_val, labels)[1] + aligned_predict(logistic, x_val, labels)[1])
    pred, proba = aligned_predict(meta, mixed, labels)
    return {"meta": meta, "hgb": hgb, "logistic": logistic}, pred, proba


def fit_multilabel(name, x_train, y_bits, x_val):
    if name == "logistic":
        base = LogisticRegression(max_iter=400, class_weight="balanced", random_state=SEED)
    elif name == "extra_trees":
        base = ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=1)
    elif name == "hist_gradient_boosting":
        base = HistGradientBoostingClassifier(max_iter=120, max_depth=6, random_state=SEED)
    elif name == "random_forest":
        base = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=1)
    elif name == "xgboost":
        from xgboost import XGBClassifier
        base = XGBClassifier(n_estimators=120, max_depth=4, random_state=SEED, n_jobs=1, verbosity=0)
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier
        base = LGBMClassifier(n_estimators=120, max_depth=6, random_state=SEED, n_jobs=1, verbose=-1)
    elif name == "catboost":
        from catboost import CatBoostClassifier
        base = CatBoostClassifier(iterations=120, depth=6, random_seed=SEED, verbose=False, allow_writing_files=False)
    else:
        raise KeyError(name)
    model = MultiOutputClassifier(base, n_jobs=1)
    model.fit(x_train, y_bits)
    columns = []
    for estimator in model.estimators_:
        proba = estimator.predict_proba(x_val)
        positive = list(estimator.classes_).index(1)
        columns.append(proba[:, positive])
    proba = np.column_stack(columns)
    return model, proba


def apply_thresholds(proba, thresholds):
    bits = proba >= np.asarray(thresholds)
    return [class_from_bits(row) for row in bits.astype(int)]


def best_thresholds(proba, y_true):
    grid = (0.4, 0.5, 0.6, 0.7, 0.8)
    best = None
    for a in grid:
        for b in grid:
            for c in grid:
                pred = apply_thresholds(proba, (a, b, c))
                score = f1_score(y_true, pred, labels=list(EIGHT), average="macro", zero_division=0)
                alarms = int(np.sum((np.asarray(y_true) == "NONE") & (np.asarray(pred) != "NONE")))
                if best is None or score > best[0] or (score == best[0] and alarms < best[1]):
                    best = (float(score), alarms, (a, b, c), pred)
    return {"thresholds": best[2], "val_macro_f1": best[0], "val_none_false_alarms": best[1], "pred": best[3]}


def train_torch(x_train, y_train, x_val, y_val, kind: str, multilabel: bool):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    x_train = np.asarray(x_train, dtype=np.float32)
    x_val = np.asarray(x_val, dtype=np.float32)
    if multilabel:
        y_train_t = torch.tensor(np.asarray(y_train), dtype=torch.float32)
        out_dim = 3
    else:
        y_train_t = torch.tensor(np.asarray(y_train), dtype=torch.long)
        out_dim = int(y_train_t.max()) + 1
    from common.nets import build_net
    dim = x_train.shape[-1]
    net = build_net(kind, dim, out_dim)
    if kind.endswith("_focal"):
        if multilabel:
            def loss_fn(logits, target):
                ce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
                prob = torch.sigmoid(logits)
                pt = prob * target + (1.0 - prob) * (1.0 - target)
                return (((1.0 - pt) ** 2) * ce).mean()
        else:
            def loss_fn(logits, target):
                ce = nn.functional.cross_entropy(logits, target, reduction="none")
                return (((1.0 - torch.exp(-ce)) ** 2) * ce).mean()
    else:
        loss_fn = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.tensor(x_train)
    xv = torch.tensor(x_val)
    best_state, best_score, wait = None, -1.0, 0
    labels = list(EIGHT) if out_dim == 8 else list(SINGLE) if not multilabel else None
    for _ in range(25):
        net.train()
        opt.zero_grad()
        loss = loss_fn(net(xt), y_train_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        net.eval()
        with torch.no_grad():
            logits = net(xv).numpy()
        if multilabel:
            pred = apply_thresholds(1 / (1 + np.exp(-logits)), (0.5, 0.5, 0.5))
            score = f1_score(y_val, pred, labels=list(EIGHT), average="macro", zero_division=0)
        else:
            pred = np.asarray(labels)[logits.argmax(axis=1)]
            score = f1_score(y_val, pred, labels=labels, average="macro", zero_division=0)
        if score > best_score:
            best_score, best_state, wait = float(score), {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 6:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        logits = net(xv).numpy()
    return net, logits


def run_suite(rows, labels, mode: str):
    parts = split_rows(rows)
    x_train = matrix(parts["train"], mode)
    x_val = matrix(parts["val"], mode)
    x_test = matrix(parts["test"], mode)
    scaler, x_train, x_val_s = scale(x_train, x_val)
    x_test_s = scaler.transform(x_test)
    y_train = [row["y"] for row in parts["train"]]
    y_val = [row["y"] for row in parts["val"]]
    y_test = [row["y"] for row in parts["test"]]
    results = []
    fitted = {}
    names = [
        "logistic", "linear_svm", "rbf_svm", "random_forest", "extra_trees", "hist_gradient_boosting",
        "gradient_boosting", "bagging", "sklearn_mlp", "xgboost", "lightgbm", "catboost",
    ]
    for name in names:
        try:
            model, pred, proba = fit_multiclass(name, x_train, y_train, x_val_s, labels)
            row = {"name": name, "status": "COMPLETED", "val": metrics(y_val, pred, labels)}
            fitted[name] = (model, "multiclass")
            results.append(row)
            print(name, round(row["val"]["macro_f1"], 4), flush=True)
        except Exception as exc:
            results.append({"name": name, "status": "FAILED", "error": str(exc)})
            print(name, "FAILED", exc, flush=True)
    try:
        model, pred, proba = average_hgb_logistic(x_train, y_train, x_val_s, labels)
        results.append({"name": "hgb_logistic_average", "status": "COMPLETED", "val": metrics(y_val, pred, labels)})
        fitted["hgb_logistic_average"] = (model, "average")
        print("hgb_logistic_average", round(results[-1]["val"]["macro_f1"], 4), flush=True)
    except Exception as exc:
        results.append({"name": "hgb_logistic_average", "status": "FAILED", "error": str(exc)})
    try:
        model, pred, proba = oof_hgb_logistic_stack(x_train, y_train, x_val_s, labels)
        results.append({"name": "oof_hgb_logistic_stack", "status": "COMPLETED", "val": metrics(y_val, pred, labels)})
        fitted["oof_hgb_logistic_stack"] = (model, "stack")
        print("oof_hgb_logistic_stack", round(results[-1]["val"]["macro_f1"], 4), flush=True)
    except Exception as exc:
        results.append({"name": "oof_hgb_logistic_stack", "status": "FAILED", "error": str(exc)})
        print("oof_hgb_logistic_stack FAILED", exc, flush=True)
    encoded = {label: index for index, label in enumerate(labels)}
    y_train_i = np.array([encoded[label] for label in y_train])
    for kind in ("mlp", "deep_mlp", "residual_mlp", "layernorm_mlp", "feature_attention", "mlp_focal"):
        try:
            net, logits = train_torch(x_train, y_train_i, x_val_s, y_val, kind, False)
            pred = np.asarray(labels)[logits.argmax(axis=1)]
            results.append({"name": f"torch_{kind}", "status": "COMPLETED", "val": metrics(y_val, pred, labels)})
            fitted[f"torch_{kind}"] = (net, "torch")
            print(f"torch_{kind}", round(results[-1]["val"]["macro_f1"], 4), flush=True)
        except Exception as exc:
            results.append({"name": f"torch_{kind}", "status": "FAILED", "error": str(exc)})
    seq_train = np.stack([sequence(row) for row in parts["train"]])
    seq_val = np.stack([sequence(row) for row in parts["val"]])
    for kind in ("cnn", "tcn", "gru", "lstm"):
        try:
            net, logits = train_torch(seq_train, y_train_i, seq_val, y_val, kind, False)
            pred = np.asarray(labels)[logits.argmax(axis=1)]
            results.append({"name": f"torch_{kind}", "status": "COMPLETED", "val": metrics(y_val, pred, labels), "input": "active_sequence_20x8"})
            fitted[f"torch_{kind}"] = (net, "torch_seq")
            print(f"torch_{kind}", round(results[-1]["val"]["macro_f1"], 4), flush=True)
        except Exception as exc:
            results.append({"name": f"torch_{kind}", "status": "FAILED", "error": str(exc)})
    return {
        "mode": mode,
        "counts": {key: len(value) for key, value in parts.items()},
        "results": results,
        "bundle": {
            "scaler": scaler, "fitted": fitted, "labels": list(labels),
            "x_test": x_test_s, "y_test": y_test, "seq_test": np.stack([sequence(row) for row in parts["test"]]),
            "x_train": x_train, "y_train": y_train, "x_val": x_val_s, "y_val": y_val,
            "ids_test": [row["id"] for row in parts["test"]],
            "cells_test": [row.get("fault_cells") for row in parts["test"]],
        },
    }


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def score_selected(bundle, name):
    model, kind = bundle["fitted"][name]
    labels = bundle["labels"]
    proba = None
    if kind in {"average", "stack"}:
        mixed = 0.5 * (
            aligned_predict(model["hgb"], bundle["x_test"], labels)[1]
            + aligned_predict(model["logistic"], bundle["x_test"], labels)[1]
        )
        if kind == "stack":
            pred, proba = aligned_predict(model["meta"], mixed, labels)
        else:
            proba = mixed
            pred = np.asarray(labels)[np.argmax(mixed, axis=1)]
    elif kind == "torch":
        import torch
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(bundle["x_test"], dtype=torch.float32)).numpy()
        proba = _softmax(logits)
        pred = np.asarray(labels)[proba.argmax(axis=1)]
    elif kind == "torch_seq":
        import torch
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(bundle["seq_test"], dtype=torch.float32)).numpy()
        proba = _softmax(logits)
        pred = np.asarray(labels)[proba.argmax(axis=1)]
    else:
        pred, proba = aligned_predict(model, bundle["x_test"], labels)
    pred = np.asarray(pred)
    return metrics(bundle["y_test"], pred, labels) | {
        "label_recall": label_recall(bundle["y_test"], pred),
        "predictions": pred.tolist(),
        "proba": None if proba is None else np.asarray(proba, dtype=np.float64),
    }


def ablation(rows, mode, labels):
    parts = split_rows(rows)
    out = []
    masks = {
        "voltage": GROUPS["voltage"],
        "temperature": GROUPS["temperature"],
        "load": GROUPS["load"],
        "voltage_temperature": GROUPS["voltage"] + GROUPS["temperature"],
        "voltage_load": GROUPS["voltage"] + GROUPS["load"],
        "all": NAMES,
    }
    index = {name: i for i, name in enumerate(NAMES)}
    y_train = [row["y"] for row in parts["train"]]
    y_val = [row["y"] for row in parts["val"]]
    full_train = matrix(parts["train"], mode)
    full_val = matrix(parts["val"], mode)
    for name, columns in masks.items():
        cols = [index[column] for column in columns]
        scaler, x_train, x_val = scale(full_train[:, cols], full_val[:, cols])
        model = make_tree("hist_gradient_boosting").fit(x_train, y_train)
        pred = model.predict(x_val)
        out.append({"features": name, "val_macro_f1": metrics(y_val, pred, labels)["macro_f1"]})
        print("ablation", name, round(out[-1]["val_macro_f1"], 4), flush=True)
    return out


def multilabel_suite(rows, mode):
    parts = split_rows(rows)
    scaler, x_train, x_val = scale(matrix(parts["train"], mode), matrix(parts["val"], mode))
    x_test = scaler.transform(matrix(parts["test"], mode))
    y_train = np.array([bits_from_class(row["y"]) for row in parts["train"]])
    y_val = [row["y"] for row in parts["val"]]
    y_test = [row["y"] for row in parts["test"]]
    rows_out = []
    fitted = {}
    for name in ("logistic", "random_forest", "extra_trees", "hist_gradient_boosting", "xgboost", "lightgbm", "catboost"):
        try:
            model, proba = fit_multilabel(name, x_train, y_train, x_val)
            tuned = best_thresholds(proba, y_val)
            rows_out.append({
                "name": f"multilabel_{name}", "status": "COMPLETED",
                "val_at_0.5": metrics(y_val, apply_thresholds(proba, (0.5, 0.5, 0.5)), EIGHT),
                "val": metrics(y_val, tuned["pred"], EIGHT),
                "thresholds": tuned["thresholds"],
            })
            fitted[f"multilabel_{name}"] = (model, tuned["thresholds"], scaler)
            print(f"multilabel_{name}", round(rows_out[-1]["val"]["macro_f1"], 4), tuned["thresholds"], flush=True)
        except Exception as exc:
            rows_out.append({"name": f"multilabel_{name}", "status": "FAILED", "error": str(exc)})
            print("multilabel", name, "FAILED", exc, flush=True)
    try:
        from sklearn.multioutput import ClassifierChain
        chain = ClassifierChain(
            LogisticRegression(max_iter=400, class_weight="balanced", random_state=SEED),
            order=[0, 1, 2],
            random_state=SEED,
        )
        chain.fit(x_train, y_train)
        raw = np.asarray(chain.predict_proba(x_val), dtype=np.float64)
        proba = raw[:, :, -1] if raw.ndim == 3 else raw
        tuned = best_thresholds(proba, y_val)
        rows_out.append({
            "name": "multilabel_classifier_chain", "status": "COMPLETED",
            "val_at_0.5": metrics(y_val, apply_thresholds(proba, (0.5, 0.5, 0.5)), EIGHT),
            "val": metrics(y_val, tuned["pred"], EIGHT),
            "thresholds": tuned["thresholds"],
        })
        fitted["multilabel_classifier_chain"] = (chain, tuned["thresholds"], "chain")
        print("multilabel_classifier_chain", round(rows_out[-1]["val"]["macro_f1"], 4), tuned["thresholds"], flush=True)
    except Exception as exc:
        rows_out.append({"name": "multilabel_classifier_chain", "status": "FAILED", "error": str(exc)})
        print("multilabel_classifier_chain FAILED", exc, flush=True)
    y_train_f = y_train.astype(np.float32)
    for kind in ("mlp", "deep_mlp", "residual_mlp", "layernorm_mlp", "feature_attention", "mlp_focal"):
        try:
            net, logits = train_torch(x_train, y_train_f, x_val, y_val, kind, True)
            proba = 1 / (1 + np.exp(-logits))
            tuned = best_thresholds(proba, y_val)
            rows_out.append({
                "name": f"multilabel_torch_{kind}", "status": "COMPLETED",
                "val_at_0.5": metrics(y_val, apply_thresholds(proba, (0.5, 0.5, 0.5)), EIGHT),
                "val": metrics(y_val, tuned["pred"], EIGHT),
                "thresholds": tuned["thresholds"],
            })
            fitted[f"multilabel_torch_{kind}"] = (net, tuned["thresholds"], "torch")
            print(f"multilabel_torch_{kind}", round(rows_out[-1]["val"]["macro_f1"], 4), flush=True)
        except Exception as exc:
            rows_out.append({"name": f"multilabel_torch_{kind}", "status": "FAILED", "error": str(exc)})
    seq_train = np.stack([sequence(row) for row in parts["train"]])
    seq_val = np.stack([sequence(row) for row in parts["val"]])
    for kind in ("cnn", "tcn", "gru", "lstm"):
        try:
            net, logits = train_torch(seq_train, y_train_f, seq_val, y_val, kind, True)
            proba = 1 / (1 + np.exp(-logits))
            tuned = best_thresholds(proba, y_val)
            rows_out.append({
                "name": f"multilabel_torch_{kind}", "status": "COMPLETED",
                "val_at_0.5": metrics(y_val, apply_thresholds(proba, (0.5, 0.5, 0.5)), EIGHT),
                "val": metrics(y_val, tuned["pred"], EIGHT),
                "thresholds": tuned["thresholds"],
                "input": "active_sequence_20x8",
            })
            fitted[f"multilabel_torch_{kind}"] = (net, tuned["thresholds"], "torch_seq")
            print(f"multilabel_torch_{kind}", round(rows_out[-1]["val"]["macro_f1"], 4), flush=True)
        except Exception as exc:
            rows_out.append({"name": f"multilabel_torch_{kind}", "status": "FAILED", "error": str(exc)})
    return {
        "results": rows_out,
        "bundle": {
            "fitted": fitted, "x_test": x_test, "y_test": y_test, "scaler": scaler,
            "seq_test": np.stack([sequence(row) for row in parts["test"]]),
            "ids_test": [row["id"] for row in parts["test"]],
            "cells_test": [row.get("fault_cells") for row in parts["test"]],
            "labels": list(FAULTS),
        },
    }


def score_multilabel(bundle, name):
    model, thresholds, kind = bundle["fitted"][name]
    if kind == "torch":
        import torch
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(bundle["x_test"], dtype=torch.float32)).numpy()
        proba = 1 / (1 + np.exp(-logits))
    elif kind == "torch_seq":
        import torch
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(bundle["seq_test"], dtype=torch.float32)).numpy()
        proba = 1 / (1 + np.exp(-logits))
    elif kind == "chain":
        raw = np.asarray(model.predict_proba(bundle["x_test"]), dtype=np.float64)
        proba = raw[:, :, -1] if raw.ndim == 3 else raw
    else:
        columns = []
        for estimator in model.estimators_:
            raw = estimator.predict_proba(bundle["x_test"])
            columns.append(raw[:, list(estimator.classes_).index(1)])
        proba = np.column_stack(columns)
    pred = apply_thresholds(proba, thresholds)
    return metrics(bundle["y_test"], pred, EIGHT) | {
        "label_recall": label_recall(bundle["y_test"], pred),
        "thresholds": list(thresholds),
        "predictions": pred,
        "proba": np.asarray(proba, dtype=np.float64),
    }


def choose(results):
    done = [row for row in results if row.get("status") == "COMPLETED" and "val" in row]
    def key(row):
        per = row["val"].get("per_class") or {}
        recalls = [item["recall"] for item in per.values()] or [0.0]
        return (row["val"]["macro_f1"], -row["val"].get("none_false_alarms", 0), min(recalls))
    return max(done, key=key)


def _cell_ids(value, found):
    if isinstance(value, dict):
        if "cell" in value or "cell_index" in value:
            found.append(str(value.get("cell", value.get("cell_index"))))
        else:
            for item in value.values():
                _cell_ids(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _cell_ids(item, found)
    elif value is not None and value != "":
        found.append(str(value))


def cell_group(cells):
    found = []
    _cell_ids(cells, found)
    uniq = set(found)
    if not uniq:
        return "empty"
    return "same_cell" if len(uniq) == 1 else "different_cells"


def audit_distribution(episodes):
    from collections import Counter
    table = {}
    cross = Counter()
    groups = Counter()
    for episode in episodes.values():
        table.setdefault(episode["y"], Counter())[episode["split"]] += 1
        cross[(episode["y"], episode["shape"])] += 1
        groups[(episode["y"], cell_group(episode.get("fault_cells")))] += 1
    splits = Counter(episode["split"] for episode in episodes.values())
    shapes = Counter(episode["shape"] for episode in episodes.values())
    return {
        "by_class": {label: {"total": sum(counter.values()), **counter} for label, counter in sorted(table.items())},
        "splits": dict(splits),
        "shapes": dict(shapes),
        "class_by_shape": [
            {"episode_class": label, "episode_shape": shape, "count": count}
            for (label, shape), count in sorted(cross.items())
        ],
        "class_by_cell_group": [
            {"episode_class": label, "cell_group": group, "count": count}
            for (label, group), count in sorted(groups.items())
        ],
    }


def without_arrays(payload):
    return {key: value for key, value in payload.items() if key not in {"predictions", "proba"}}


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"refusing to write an empty result file: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def comparison_row(result, test):
    val = result.get("val") or {}
    per = val.get("per_class") or {}
    test_per = (test or {}).get("per_class") or {}
    row = {
        "model": result["name"],
        "status": result.get("status"),
        "val_accuracy": val.get("accuracy"),
        "val_macro_f1": val.get("macro_f1"),
        "val_none_false_alarms": val.get("none_false_alarms"),
        "val_extra_fault_labels": val.get("extra_fault_labels"),
        "test_accuracy": None if not test else test.get("accuracy"),
        "test_macro_f1": None if not test else test.get("macro_f1"),
        "test_none_false_alarms": None if not test else test.get("none_false_alarms"),
        "test_extra_fault_labels": None if not test else test.get("extra_fault_labels"),
        "error": result.get("error", ""),
    }
    for label in list(per) or list(test_per):
        row[f"val_recall_{label}"] = None if label not in per else per[label]["recall"]
        row[f"test_recall_{label}"] = None if label not in test_per else test_per[label]["recall"]
    return row


def class_rows(model, split, metric):
    return [
        {"model": model, "split": split, "label": label, **item}
        for label, item in metric.get("per_class", {}).items()
    ]


def confusion_rows(model, metric):
    labels = list(metric.get("per_class", {}))
    return [
        {"model": model, "truth": truth, "prediction": pred, "count": metric["confusion"][i][j]}
        for i, truth in enumerate(labels)
        for j, pred in enumerate(labels)
    ]


def prediction_rows(ids, y_true, y_pred, proba, labels):
    rows = []
    for index, episode_id in enumerate(ids):
        row = {"episode_id": episode_id, "truth": y_true[index], "prediction": y_pred[index]}
        if proba is not None:
            for label_index, label in enumerate(labels):
                row[f"p_{label}"] = f"{float(proba[index, label_index]):.6f}"
        rows.append(row)
    return rows


def score_all(bundle, results, scorer):
    scored = []
    for result in results:
        if result.get("status") != "COMPLETED" or result["name"] not in bundle["fitted"]:
            continue
        test = scorer(bundle, result["name"])
        scored.append({"name": result["name"], "test": test})
    return scored


def file_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_selected(directory: Path, name: str, bundle, thresholds, dataset_sha: str):
    import joblib
    directory.mkdir(parents=True, exist_ok=True)
    packed = bundle["fitted"][name]
    if len(packed) == 2:
        model, kind = packed
    else:
        model, _, kind = packed
        if not isinstance(kind, str):
            kind = "multioutput"
    scaler = bundle["scaler"]
    labels = bundle.get("labels", list(EIGHT))
    joblib.dump(scaler, directory / "preprocessing.joblib")
    model_path = directory / "model.joblib"
    if kind in {"torch", "torch_seq"}:
        import torch
        model_path = directory / "model.pt"
        torch.save({"state_dict": model.state_dict(), "kind": kind, "name": name}, model_path)
    else:
        joblib.dump(model, model_path)
    schema = {
        "feature_names": NAMES,
        "feature_order": NAMES,
        "label_order": list(labels),
        "multilabel_bit_order": list(FAULTS),
        "team_multilabel_order": ["esr", "leak", "heat"],
        "observation": "causal_prefix20",
    }
    (directory / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    if thresholds is not None:
        (directory / "thresholds.json").write_text(
            json.dumps({"order": list(FAULTS), "thresholds": list(thresholds)}, indent=2),
            encoding="utf-8",
        )
    import sklearn
    versions = {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
    try:
        import torch
        versions["torch"] = torch.__version__
    except Exception:
        pass
    manifest = {
        "model_name": name,
        "algorithm": kind,
        "features": NAMES,
        "label_order": list(labels),
        "preprocessing": "StandardScaler fit on the official train split only",
        "thresholds": None if thresholds is None else {"order": list(FAULTS), "values": list(thresholds)},
        "library_versions": versions,
        "training": {"seed": SEED, "observation": "causal_prefix20"},
        "baseline_code_commit": "a52040d91459d2b6c0ad711b88b811ad7e9b5674",
        "dataset_sha256": dataset_sha,
        "model_sha256": file_sha256(model_path),
        "evaluation_protocol": "validation macro F1 selects the model; official test is scored after that choice",
        "commanded_injection_limit": "Labels are commanded fault combinations, not independently verified natural faults.",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    episodes, audit = stream_episodes(args.data)
    distribution = audit_distribution(episodes)
    audit["distribution"] = distribution
    print("episodes", audit["episodes"], audit["record_counts"], flush=True)
    all_rows = rows_of(episodes, None)
    single_rows = rows_of(episodes, SINGLE)
    from collections import defaultdict
    pulses = defaultdict(list)
    for row in all_rows:
        if row["split"] == "train":
            pulses[row["y"]].append(len(row["pulse_mv"]))
    audit["train_mean_loaded_pulses"] = {
        label: {"episodes": len(values), "mean_pulses": float(np.mean(values)) if values else None}
        for label, values in sorted(pulses.items())
    }
    lengths = defaultdict(list)
    for row in all_rows:
        if row["split"] == "train":
            lengths[row["y"]].append(int(np.sum(np.asarray(row["stage"]) == "active")))
    audit["train_active_samples"] = {
        label: {"episodes": len(values), "mean": float(np.mean(values)), "min": int(min(values)), "max": int(max(values))}
        for label, values in sorted(lengths.items())
    }
    length_model = make_tree("hist_gradient_boosting")
    train_rows = [row for row in all_rows if row["split"] == "train"]
    val_rows = [row for row in all_rows if row["split"] == "val"]
    length_model.fit(
        np.array([[float(np.sum(np.asarray(row["stage"]) == "active"))] for row in train_rows]),
        [row["y"] for row in train_rows],
    )
    length_pred = length_model.predict(
        np.array([[float(np.sum(np.asarray(row["stage"]) == "active"))] for row in val_rows])
    )
    audit["active_length_only_val_macro_f1"] = metrics([row["y"] for row in val_rows], length_pred, EIGHT)["macro_f1"]
    audit["loaded_sample_timestamps"] = "null on inspected ESR episodes; causal pulse sag is therefore unused"
    audit["prefix_samples"] = 20
    write_json(ROOT / "results" / "dataset_audit.json", audit)
    print("single", {key: len(value) for key, value in split_rows(single_rows).items()}, flush=True)
    feature_audit = ablation(all_rows, "causal_prefix20", EIGHT)
    write_json(ROOT / "results" / "experiment_b" / "feature_ablation.json", feature_audit)
    single_ablation = ablation(single_rows, "causal_prefix20", SINGLE)
    write_json(ROOT / "results" / "experiment_a" / "feature_ablation.json", single_ablation)
    print("experiment A", flush=True)
    experiment_a = run_suite(single_rows, SINGLE, "causal_prefix20")
    chosen_a = choose(experiment_a["results"])
    tests_a = score_all(experiment_a["bundle"], experiment_a["results"], score_selected)
    by_a = {row["name"]: row["test"] for row in tests_a}
    test_a = by_a[chosen_a["name"]]
    write_csv(
        ROOT / "results" / "experiment_a" / "model_comparison.csv",
        [comparison_row(row, without_arrays(by_a.get(row["name"]))) for row in experiment_a["results"]],
    )
    write_csv(ROOT / "results" / "experiment_a" / "class_metrics.csv", class_rows(chosen_a["name"], "test", test_a))
    write_csv(ROOT / "results" / "experiment_a" / "confusion_matrix.csv", confusion_rows(chosen_a["name"], test_a))
    write_csv(
        ROOT / "results" / "experiment_a" / "episode_predictions.csv",
        prediction_rows(experiment_a["bundle"]["ids_test"], experiment_a["bundle"]["y_test"], test_a["predictions"], test_a["proba"], SINGLE),
    )
    write_csv(
        ROOT / "results" / "experiment_a" / "feature_ablation.csv",
        single_ablation,
    )
    experiment_a_public = {
        "selection_rule": "highest validation episode macro F1; ties break toward fewer NONE false alarms. Test scores below were computed after this choice and were not used to change it.",
        "chosen": chosen_a["name"],
        "val": chosen_a["val"],
        "results": experiment_a["results"],
        "test": without_arrays(test_a),
        "test_of_trained_models": {row["name"]: without_arrays(row["test"]) for row in tests_a},
        "blocked_saved_weights": [
            {"name": "team_softmax_mlp", "status": "BLOCKED", "reason": "origin/main a52040d has no weight file"},
            {"name": "team_multilabel_mlp", "status": "BLOCKED", "reason": "origin/main a52040d has no weight file"},
            {"name": "prior_hgb_logistic_average_weights", "status": "INCOMPATIBLE", "reason": "saved model expects 44 window features from an older pack-window contract, including persistence residuals; this study uses a 32-d causal episode vector"},
        ],
    }
    write_json(ROOT / "results" / "experiment_a" / "final_selection.json", experiment_a_public)
    save_selected(ROOT / "models" / "experiment_a" / "best_model", chosen_a["name"], experiment_a["bundle"], None, audit["sha256"])
    print("experiment B multiclass", flush=True)
    experiment_b_mc = run_suite(all_rows, EIGHT, "causal_prefix20")
    chosen_mc = choose(experiment_b_mc["results"])
    tests_mc = score_all(experiment_b_mc["bundle"], experiment_b_mc["results"], score_selected)
    by_mc = {row["name"]: row["test"] for row in tests_mc}
    test_mc = by_mc[chosen_mc["name"]]
    print("experiment B multilabel", flush=True)
    experiment_b_ml = multilabel_suite(all_rows, "causal_prefix20")
    chosen_ml = choose(experiment_b_ml["results"])
    tests_ml = score_all(experiment_b_ml["bundle"], experiment_b_ml["results"], score_multilabel)
    by_ml = {row["name"]: row["test"] for row in tests_ml}
    test_ml = by_ml[chosen_ml["name"]]
    if chosen_ml["val"]["macro_f1"] > chosen_mc["val"]["macro_f1"]:
        winner = {"family": "multilabel", "name": chosen_ml["name"], "val_macro_f1": chosen_ml["val"]["macro_f1"]}
        winner_test = test_ml
        winner_bundle = experiment_b_ml["bundle"]
        winner_thresholds = test_ml["thresholds"]
    else:
        winner = {"family": "multiclass", "name": chosen_mc["name"], "val_macro_f1": chosen_mc["val"]["macro_f1"]}
        winner_test = test_mc
        winner_bundle = experiment_b_mc["bundle"]
        winner_thresholds = None
    single_mask = [label in SINGLE for label in winner_bundle["y_test"]]
    single_true = [label for label, keep in zip(winner_bundle["y_test"], single_mask) if keep]
    single_pred = [label for label, keep in zip(winner_test["predictions"], single_mask) if keep]
    single_subset = metrics(single_true, single_pred, SINGLE)
    compound_mask = [not keep for keep in single_mask]
    compound_true = [label for label, keep in zip(winner_bundle["y_test"], compound_mask) if keep]
    compound_pred = [label for label, keep in zip(winner_test["predictions"], compound_mask) if keep]
    compound_subset = metrics(compound_true, compound_pred, EIGHT) if compound_true else {}
    cell_rows = []
    for truth, pred, cells in zip(winner_bundle["y_test"], winner_test["predictions"], winner_bundle["cells_test"]):
        if truth in SINGLE:
            continue
        cell_rows.append({"cell_group": cell_group(cells), "truth": truth, "prediction": pred, "exact": int(truth == pred)})
    write_csv(ROOT / "results" / "experiment_b" / "model_comparison.csv",
              [comparison_row(row, without_arrays(by_mc.get(row["name"]))) for row in experiment_b_mc["results"]]
              + [comparison_row(row, without_arrays(by_ml.get(row["name"]))) for row in experiment_b_ml["results"]])
    write_csv(ROOT / "results" / "experiment_b" / "multiclass_results.csv",
              [comparison_row(row, without_arrays(by_mc.get(row["name"]))) for row in experiment_b_mc["results"]])
    write_csv(ROOT / "results" / "experiment_b" / "multilabel_results.csv",
              [comparison_row(row, without_arrays(by_ml.get(row["name"]))) for row in experiment_b_ml["results"]])
    write_csv(ROOT / "results" / "experiment_b" / "class_metrics.csv", class_rows(winner["name"], "test", winner_test))
    write_csv(ROOT / "results" / "experiment_b" / "confusion_matrix.csv", confusion_rows(winner["name"], winner_test))
    write_csv(ROOT / "results" / "experiment_b" / "feature_ablation.csv", feature_audit)
    labels_for_pred = list(EIGHT)
    proba = winner_test.get("proba")
    if proba is not None and proba.shape[1] == 3:
        labels_for_pred = list(FAULTS)
    write_csv(
        ROOT / "results" / "experiment_b" / "episode_predictions.csv",
        prediction_rows(winner_bundle["ids_test"], winner_bundle["y_test"], winner_test["predictions"], proba, labels_for_pred),
    )
    write_csv(ROOT / "results" / "experiment_b" / "single_subset_metrics.csv", class_rows(winner["name"], "single_fault_test", single_subset))
    if compound_subset:
        write_csv(ROOT / "results" / "experiment_b" / "compound_subset_metrics.csv", class_rows(winner["name"], "compound_test", compound_subset))
    if cell_rows:
        write_csv(ROOT / "results" / "experiment_b" / "compound_cell_groups.csv", cell_rows)
    threshold_rows = []
    for row in experiment_b_ml["results"]:
        if row.get("status") != "COMPLETED":
            continue
        threshold_rows.append({
            "model": row["name"],
            "thresholds": ",".join(str(value) for value in row.get("thresholds", [])),
            "val_macro_f1": row["val"]["macro_f1"],
            "val_macro_f1_at_0.5": row.get("val_at_0.5", {}).get("macro_f1"),
            "val_none_false_alarms": row["val"]["none_false_alarms"],
        })
    write_csv(ROOT / "results" / "experiment_b" / "threshold_results.csv", threshold_rows)
    from sklearn.metrics import average_precision_score, hamming_loss, jaccard_score, roc_auc_score
    bit_true = np.array([bits_from_class(label) for label in winner_bundle["y_test"]])
    bit_pred = np.array([bits_from_class(label) for label in winner_test["predictions"]])
    label_metrics = {
        "micro_f1": float(f1_score(bit_true, bit_pred, average="micro", zero_division=0)),
        "label_macro_f1": float(f1_score(bit_true, bit_pred, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(bit_true, bit_pred)),
        "jaccard_samples": float(jaccard_score(bit_true, bit_pred, average="samples", zero_division=0)),
    }
    if proba is not None and proba.shape[1] == 3:
        for index, fault in enumerate(FAULTS):
            label_metrics[f"{fault}_auroc"] = float(roc_auc_score(bit_true[:, index], proba[:, index]))
            label_metrics[f"{fault}_average_precision"] = float(average_precision_score(bit_true[:, index], proba[:, index]))
    write_json(ROOT / "results" / "experiment_b" / "label_metrics.json", label_metrics)
    write_json(ROOT / "results" / "experiment_b" / "final_selection.json", {
        "selection_rule": "highest validation 8-class macro F1; ties break toward fewer NONE false alarms. Thresholds use validation only. Test scores were not used to change the choice.",
        "chosen": winner,
        "multiclass_val_winner": chosen_mc["name"],
        "multilabel_val_winner": chosen_ml["name"],
        "multiclass_results": experiment_b_mc["results"],
        "multilabel_results": experiment_b_ml["results"],
        "multiclass_test": without_arrays(test_mc),
        "multilabel_test": without_arrays(test_ml),
        "test_of_multiclass_models": {row["name"]: without_arrays(row["test"]) for row in tests_mc},
        "test_of_multilabel_models": {row["name"]: without_arrays(row["test"]) for row in tests_ml},
        "single_fault_subset_of_winner": without_arrays(single_subset),
        "compound_subset_of_winner": without_arrays(compound_subset) if compound_subset else {},
        "label_metrics": label_metrics,
        "observation": "causal_prefix20 keeps the baseline and the first 20 active samples. It does not use the rest of a longer injection, post, drain, or rest. Loaded-sample timestamps in this file are null, so pulse sag is not used. This is not the 20 s per-cell edge replay.",
        "team_saved_weights": "BLOCKED",
        "team_saved_weights_reason": "origin/main a52040d has the training code and the 2026-11-23 report, but no classifier weight file and no v1 edge package",
        "report_reference_not_recomputed": {
            "source": "docs/results/2026-11-23_fault_dataset.md on origin/main a52040d",
            "episode_accuracy": 0.800,
            "episode_macro_f1": 0.739,
            "evaluation": "edge replay of residual + load ESR + 20 s multilabel MLP, not this end-of-hold feature vector",
        },
        "not_run": [
            {"name": "asymmetric_loss", "status": "SKIPPED_WITH_REASON", "reason": "binary focal loss was trained; asymmetric loss was not added"},
            {"name": "platt_or_isotonic", "status": "SKIPPED_WITH_REASON", "reason": "the 116 validation episodes were already used for the threshold grid; a second calibration fit on the same rows was not run"},
            {"name": "pi_edge_replay", "status": "BLOCKED", "reason": "saved residual, load-ESR, and classifier weights for that replay are not in origin/main"},
        ],
    })
    save_selected(
        ROOT / "models" / "experiment_b" / "best_model",
        winner["name"],
        winner_bundle,
        winner_thresholds,
        audit["sha256"],
    )
    print("chosen", winner, flush=True)


if __name__ == "__main__":
    main()
