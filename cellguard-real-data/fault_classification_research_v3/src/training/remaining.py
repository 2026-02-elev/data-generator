"""Experiments the first pass does not cover.

Validation chooses thresholds. This module does not read test metrics to change a model.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from data.cache import NAMES
from evaluation.metrics import class_from_bits, summarize
from models.nets import fit_network, predict_logits
from replay.rules import per_fault_persistence, sticky_last
from training.engine import (
    EIGHT,
    ROOT,
    SINGLE,
    Registry,
    class_scores,
    collect,
    encode,
    make_estimator,
    metric_row,
    positive_scores,
    predict_bits,
    refit_bits,
    run_recorded,
    view,
    write_json,
)

CUTS = (0.35, 0.5, 0.65, 0.8, 0.9)
PERSIST = (3, 3, 3)


def _status(registry: Registry, experiment_id: str) -> str:
    return registry.rows.get(experiment_id, {}).get("status", "")


def _done(registry: Registry, experiment_id: str) -> bool:
    return _status(registry, experiment_id) in {"COMPLETED", "BLOCKED"}


def _block(registry, experiment_id, family, task, feature, window_s, reason):
    if _done(registry, experiment_id):
        return
    registry.add(metric_row(experiment_id, family, task, feature, window_s, "BLOCKED", 0, {}, "", reason))
    write_json(ROOT / "results" / "validation" / f"{experiment_id}.json", {"status": "BLOCKED", "error": reason, "metrics": {}})
    print("blocked", experiment_id, flush=True)


def _items(ctx, split, task):
    allowed = set(SINGLE if task == "single" else EIGHT)
    for item in ctx["packed"]:
        if item["split"] != split:
            continue
        if task == "single" and item["y"] not in allowed:
            continue
        yield item


def _official(ctx, split, task):
    source = ctx["audit"]["single_by_split"] if task == "single" else ctx["audit"]["split_counts"]
    return source.get(split)


def _table(ctx, split, task, labels, calls):
    truth, pred = [], []
    for item in _items(ctx, split, task):
        if item["id"] not in calls:
            continue
        truth.append(item["y"])
        pred.append(calls[item["id"]])
    table = summarize(truth, pred, labels)
    official = _official(ctx, split, task) or 0
    coverage = len(truth) / official if official else None
    return table, coverage


def _matrix(ctx, item, task):
    scaler = ctx["single_scaler"] if task == "single" else ctx["scaler"]
    feature = ctx["single_feature"] if task == "single" else ctx["feature"]
    columns = ctx["columns"]
    return scaler.transform(view(item, feature, ctx["baseline"], columns))


def _best_cut(proba, items):
    best_cut, best_table = 0.5, None
    tried = []
    truth = [item["y"] for item in items]
    ids = [item["id"] for item in items]
    for cut in CUTS:
        pred = [per_fault_persistence(proba[item_id], (cut, cut, cut), PERSIST) for item_id in ids]
        table = summarize(truth, pred, EIGHT)
        tried.append({"threshold": cut, "macro_f1": table["macro_f1"], "none_false_alarm_rate": table["none_false_alarm_rate"]})
        if best_table is None or table["macro_f1"] > best_table["macro_f1"]:
            best_cut, best_table = cut, table
    return best_cut, best_table, tried


def _calls_from_proba(proba, items, cut):
    if isinstance(cut, (int, float)):
        cut = (cut, cut, cut)
    cuts = tuple(float(value) for value in cut)
    return {item["id"]: per_fault_persistence(proba[item["id"]], cuts, PERSIST) for item in items}


def _plan_cuts():
    path = ROOT / "configs" / "frozen_test_plan.json"
    if not path.exists():
        return (0.5, 0.5, 0.5)
    values = json.loads(path.read_text(encoding="utf-8")).get("thresholds") or [0.5, 0.5, 0.5]
    return tuple(float(value) for value in values)


def _bit_proba(models, ctx, split):
    out = {}
    for item in _items(ctx, split, "compound"):
        out[item["id"]] = predict_bits(models, _matrix(ctx, item, "compound"))
    return out


def _fit_bits(ctx, name, mask=None, sample_weight=None):
    features = ctx["train_x"] if mask is None else ctx["train_x"][mask]
    target = ctx["bits"] if mask is None else ctx["bits"][mask]
    weight = None if sample_weight is None else (sample_weight if mask is None else sample_weight[mask])
    return refit_bits(features, target, name, weight)


def _record_bits(registry, ctx, experiment_id, family, proba, cut=None):
    items = list(_items(ctx, "val", "compound"))
    if cut is None:
        cut, _table_at, tried = _best_cut(proba, items)
    else:
        tried = []
    calls = _calls_from_proba(proba, items, cut)
    table, coverage = _table(ctx, "val", "compound", EIGHT, calls)

    def run(table=table, coverage=coverage, cut=cut, tried=tried):
        return table, {"coverage": coverage, "threshold": cut, "threshold_grid": tried}

    return run_recorded(registry, experiment_id, family, "compound", ctx["feature"], ctx["window_s"], run)


def _class_calls(model, ctx, task, labels, split="val"):
    calls = {}
    for item in _items(ctx, split, task):
        scores = class_scores(model, _matrix(ctx, item, task), len(labels))
        calls[item["id"]] = sticky_last([labels[int(index)] for index in scores.argmax(axis=1)], 3)
    return calls


def _average_class_calls(models, ctx, task, labels, weights=None, split="val"):
    calls = {}
    weights = np.ones(len(models)) if weights is None else np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    for item in _items(ctx, split, task):
        matrix = _matrix(ctx, item, task)
        total = None
        for weight, model in zip(weights, models):
            scores = class_scores(model, matrix, len(labels))
            total = scores * weight if total is None else total + scores * weight
        calls[item["id"]] = sticky_last([labels[int(index)] for index in total.argmax(axis=1)], 3)
    return calls


def _context():
    payload = joblib.load(ROOT / "results" / "cache" / "selected.joblib")
    study_path = ROOT / "results" / "feature_study.json"
    feature, columns = "F0", None
    if study_path.exists():
        study = json.loads(study_path.read_text(encoding="utf-8"))
        feature = study.get("chosen") or "F0"
        columns = None if study.get("columns") is None else np.asarray(study["columns"], dtype=int)
    packed = payload["packed"]
    baseline = np.asarray(payload["baseline"], dtype=float)
    raw, names, bits, groups = collect(packed, "train", feature, baseline, columns, "compound", 8)
    scaler = StandardScaler().fit(raw)
    single_raw, single_names, single_bits, single_groups = collect(packed, "train", feature, baseline, columns, "single", 8)
    single_scaler = StandardScaler().fit(single_raw)
    return {
        "packed": packed,
        "audit": payload["audit"],
        "baseline": baseline,
        "window_s": int(payload["window_s"]),
        "feature": feature,
        "single_feature": feature,
        "columns": columns,
        "train_x": scaler.transform(raw),
        "names": names,
        "bits": bits.astype(int),
        "groups": groups,
        "scaler": scaler,
        "single_x": single_scaler.transform(single_raw),
        "single_names": single_names,
        "single_bits": single_bits.astype(int),
        "single_groups": single_groups,
        "single_scaler": single_scaler,
        "raw_compound": raw,
    }


def _search_weights():
    roots = [Path(r"D:\Github repos\mlops_backend"), Path(r"D:\Github repos\ML_model"), ROOT.parents[1]]
    found = []
    skip = {".venv", "node_modules", ".git", "__pycache__", "results", "cache"}
    for root in roots:
        if not root.exists():
            found.append({"root": str(root.name), "exists": False})
            continue
        hits = []
        for path in root.rglob("*"):
            if any(part in skip for part in path.parts):
                continue
            if path.suffix.lower() not in {".joblib", ".pt", ".pth", ".onnx", ".npz"}:
                continue
            if path.stat().st_size > 200_000_000:
                continue
            hits.append(path.name)
            if len(hits) >= 20:
                break
        found.append({"root": root.name, "exists": True, "weight_files": hits})
    return found


def run_team(registry, ctx):
    feature, window_s = ctx["feature"], ctx["window_s"]
    found = _search_weights()
    write_json(ROOT / "results" / "team_weight_search.json", found)
    reason = (
        "로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. "
        "테스트용 더미 가중치는 팀 저장 모델이 아니다."
    )
    for name in (
        "team_saved_classifier",
        "team_saved_residual",
        "team_saved_load_esr",
        "team_saved_edge_replay",
        "team_saved_multilabel",
    ):
        _block(registry, name, "team_saved", "compound", feature, window_s, reason)
    _block(
        registry,
        "team_full_17d_retrain",
        "team_reference",
        "compound",
        "F1",
        window_s,
        "전류 측정과 저장된 잔차 계수가 없어 팀 17차원 벡터를 만들 수 없다. 0으로 채우지 않았다.",
    )
    if _done(registry, "TEAM_ARCHITECTURE_RETRAINED_PARTIAL_SENSOR"):
        return
    raw, labels, _bits, _groups = collect(ctx["packed"], "train", "F1", ctx["baseline"], None, "compound", 8)
    scaler = StandardScaler().fit(raw)
    train_x = scaler.transform(raw)
    train_y = encode(labels, EIGHT)
    val_raw, val_labels, _b, _g = collect(ctx["packed"], "val", "F1", ctx["baseline"], None, "compound", 4)
    model, history = fit_network("mlp", train_x, train_y, scaler.transform(val_raw)[:800], encode(val_labels, EIGHT)[:800], False, "ce", epochs=8, n_out=len(EIGHT))

    def decide(item, model=model, scaler=scaler):
        matrix = scaler.transform(view(item, "F1", ctx["baseline"], None))
        logits = predict_logits(model, matrix.astype(np.float32))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return sticky_last([EIGHT[int(index)] for index in probs.argmax(axis=1)], 3)

    calls = {item["id"]: decide(item) for item in _items(ctx, "val", "compound")}
    table, coverage = _table(ctx, "val", "compound", EIGHT, calls)

    def run(table=table, coverage=coverage, history=history):
        return table, {"coverage": coverage, "history": history, "not_team_saved_weights": True, "features": "partial sensor 5 values x 4 cells"}

    run_recorded(registry, "TEAM_ARCHITECTURE_RETRAINED_PARTIAL_SENSOR", "team_reference", "compound", "F1", window_s, run)


def run_single_special(registry, ctx):
    feature, window_s = ctx["feature"], ctx["window_s"]
    x, names, groups = ctx["single_x"], ctx["single_names"], ctx["single_groups"]
    y = encode(names, SINGLE)
    fault = names != "NONE"
    three = ("ESR", "LEAK", "HEAT")

    def record(experiment_id, family, calls):
        table, coverage = _table(ctx, "val", "single", SINGLE, calls)

        def run(table=table, coverage=coverage):
            return table, {"coverage": coverage}

        run_recorded(registry, experiment_id, family, "single", feature, window_s, run)

    if not _done(registry, "single_hierarchy_binary_3class"):
        binary = make_estimator("logistic", 2).fit(x, fault.astype(int))
        fault_model = make_estimator("lightgbm", 3).fit(x[fault], encode(names[fault], three))
        calls = {}
        for item in _items(ctx, "val", "single"):
            matrix = _matrix(ctx, item, "single")
            gate = positive_scores(binary, matrix) >= 0.5
            scores = class_scores(fault_model, matrix, 3)
            labels = []
            for index in range(len(matrix)):
                labels.append(three[int(scores[index].argmax())] if gate[index] else "NONE")
            calls[item["id"]] = sticky_last(labels, 3)
        record("single_hierarchy_binary_3class", "hierarchy_single", calls)

    if not _done(registry, "single_hierarchy_binary_ovr"):
        ovr = {label: make_estimator("logistic", 2).fit(x, (names == label).astype(int)) for label in three}
        calls = {}
        for item in _items(ctx, "val", "single"):
            matrix = _matrix(ctx, item, "single")
            stack = np.column_stack([positive_scores(ovr[label], matrix) for label in three])
            labels = [three[int(row.argmax())] if row.max() >= 0.5 else "NONE" for row in stack]
            calls[item["id"]] = sticky_last(labels, 3)
        record("single_hierarchy_binary_ovr", "hierarchy_single", calls)

    if not _done(registry, "single_hierarchy_anomaly_3class"):
        from sklearn.ensemble import IsolationForest

        normal = x[names == "NONE"]
        forest = IsolationForest(n_estimators=50, random_state=0, n_jobs=1).fit(normal)
        cut = float(np.quantile(-forest.decision_function(normal), 0.95))
        fault_model = make_estimator("lightgbm", 3).fit(x[fault], encode(names[fault], three))
        calls = {}
        for item in _items(ctx, "val", "single"):
            matrix = _matrix(ctx, item, "single")
            anomaly = -forest.decision_function(matrix) >= cut
            scores = class_scores(fault_model, matrix, 3)
            labels = [three[int(scores[index].argmax())] if anomaly[index] else "NONE" for index in range(len(matrix))]
            calls[item["id"]] = sticky_last(labels, 3)
        record("single_hierarchy_anomaly_3class", "hierarchy_single", calls)

    base_names = ["logistic", "hist_gradient_boosting", "lightgbm", "catboost", "extra_trees"]
    single_ids = (
        "single_ensemble_soft_voting", "single_ensemble_hgb_logistic", "single_ensemble_lgbm_catboost",
        "single_ensemble_weighted_voting", "single_ensemble_oof_stack", "single_ensemble_tree_mlp",
    )
    fitted = {}
    if any(not _done(registry, experiment_id) for experiment_id in single_ids):
        fitted = {name: make_estimator(name, len(SINGLE)).fit(x, y) for name in base_names}
    if not _done(registry, "single_ensemble_soft_voting"):
        record("single_ensemble_soft_voting", "ensemble_single", _average_class_calls([fitted[name] for name in base_names], ctx, "single", SINGLE))
    if not _done(registry, "single_ensemble_hgb_logistic"):
        record("single_ensemble_hgb_logistic", "ensemble_single", _average_class_calls([fitted["hist_gradient_boosting"], fitted["logistic"]], ctx, "single", SINGLE))
    if not _done(registry, "single_ensemble_lgbm_catboost"):
        record("single_ensemble_lgbm_catboost", "ensemble_single", _average_class_calls([fitted["lightgbm"], fitted["catboost"]], ctx, "single", SINGLE))
    if not _done(registry, "single_ensemble_weighted_voting") or not _done(registry, "single_ensemble_oof_stack"):
        fold = GroupKFold(n_splits=3)
        oof = np.zeros((len(x), len(SINGLE)))
        weights = []
        for name in ("logistic", "extra_trees", "lightgbm"):
            column = np.zeros((len(x), len(SINGLE)))
            for train_index, test_index in fold.split(x, y, groups):
                model = make_estimator(name, len(SINGLE)).fit(x[train_index], y[train_index])
                column[test_index] = class_scores(model, x[test_index], len(SINGLE))
            oof += column
            weights.append(max(float(np.mean(column.argmax(axis=1) == y)), 0.05))
        oof /= 3.0
        if not _done(registry, "single_ensemble_weighted_voting"):
            record(
                "single_ensemble_weighted_voting",
                "ensemble_single",
                _average_class_calls([fitted[name] for name in ("logistic", "extra_trees", "lightgbm")], ctx, "single", SINGLE, weights),
            )
        if not _done(registry, "single_ensemble_oof_stack"):
            meta = LogisticRegression(max_iter=300).fit(oof, y)
            bases = [fitted[name] for name in ("logistic", "extra_trees", "lightgbm")]
            calls = {}
            for item in _items(ctx, "val", "single"):
                matrix = _matrix(ctx, item, "single")
                averaged = np.mean([class_scores(model, matrix, len(SINGLE)) for model in bases], axis=0)
                scores = class_scores(meta, averaged, len(SINGLE))
                calls[item["id"]] = sticky_last([SINGLE[int(index)] for index in scores.argmax(axis=1)], 3)
            record("single_ensemble_oof_stack", "ensemble_single", calls)
    if not _done(registry, "single_ensemble_tree_mlp"):
        val_x = ctx["single_x"][:400]
        val_y = y[:400]
        mlp, _history = fit_network("mlp", x.astype(np.float32), y, val_x.astype(np.float32), val_y, False, "ce", epochs=6, n_out=len(SINGLE))
        calls = {}
        tree = fitted["lightgbm"]
        for item in _items(ctx, "val", "single"):
            matrix = _matrix(ctx, item, "single")
            tree_p = class_scores(tree, matrix, len(SINGLE))
            logits = predict_logits(mlp, matrix.astype(np.float32))
            torch_p = np.exp(logits - logits.max(axis=1, keepdims=True))
            torch_p /= torch_p.sum(axis=1, keepdims=True)
            average = 0.5 * (tree_p + torch_p)
            calls[item["id"]] = sticky_last([SINGLE[int(index)] for index in average.argmax(axis=1)], 3)
        record("single_ensemble_tree_mlp", "ensemble_single", calls)


def _sequence_arrays(ctx, split, cap):
    rows, targets = [], []
    mean = ctx["seq_mean"]
    std = ctx["seq_std"]
    for item in ctx["packed"]:
        if item["split"] != split or item.get("seq") is None:
            continue
        keep = [index for index, row in enumerate(item["bits"]) if row[0] >= 0]
        if not keep:
            continue
        chosen = np.asarray(keep)
        if len(chosen) > cap:
            chosen = chosen[np.linspace(0, len(chosen) - 1, cap).astype(int)]
        seq = (item["seq"][chosen] - mean) / std
        rows.append(seq)
        targets.append(item["bits"][chosen])
    return np.concatenate(rows).astype(np.float32), np.vstack(targets).astype(np.float32)


def _fit_sequence_bits(ctx, kind):
    source, target = _sequence_arrays(ctx, "train", 4)
    model, history = fit_network(kind, source, target, source[:256], target[:256], True, "bce", epochs=4)
    return model, history


def _sequence_val_proba(ctx, model):
    mean, std = ctx["seq_mean"], ctx["seq_std"]
    out = {}
    for item in _items(ctx, "val", "compound"):
        seq = (item["seq"] - mean) / std
        logits = predict_logits(model, seq.astype(np.float32))
        out[item["id"]] = 1.0 / (1.0 + np.exp(-logits))
    return out


def run_compound_special(registry, ctx):
    feature, window_s = ctx["feature"], ctx["window_s"]
    needed = not all(
        _done(registry, experiment_id)
        for experiment_id in (
            "compound_ensemble_lgbm_xgb",
            "compound_ensemble_lgbm_catboost",
            "compound_ensemble_et_lgbm",
            "compound_ensemble_weighted",
            "compound_ensemble_rank",
            "compound_ensemble_oof_stack",
            "compound_ensemble_chains",
            "compound_ensemble_hierarchy",
            "compound_ensemble_normal_gates",
        )
    )
    bit_names = ["lightgbm", "xgboost", "catboost", "extra_trees", "logistic"]
    fitted = {}
    proba = {}
    if needed or not _done(registry, "compound_ensemble_catboost_mlp"):
        for name in bit_names:
            fitted[name] = _fit_bits(ctx, name)
            proba[name] = _bit_proba(fitted[name], ctx, "val")
    if fitted and not _done(registry, "compound_ensemble_lgbm_xgb"):
        _record_bits(registry, ctx, "compound_ensemble_lgbm_xgb", "ensemble", {key: 0.5 * (proba["lightgbm"][key] + proba["xgboost"][key]) for key in proba["lightgbm"]})
    if fitted and not _done(registry, "compound_ensemble_lgbm_catboost"):
        _record_bits(registry, ctx, "compound_ensemble_lgbm_catboost", "ensemble", {key: 0.5 * (proba["lightgbm"][key] + proba["catboost"][key]) for key in proba["lightgbm"]})
    if fitted and not _done(registry, "compound_ensemble_et_lgbm"):
        _record_bits(registry, ctx, "compound_ensemble_et_lgbm", "ensemble", {key: 0.5 * (proba["extra_trees"][key] + proba["lightgbm"][key]) for key in proba["lightgbm"]})
    if fitted and not _done(registry, "compound_ensemble_weighted"):
        _record_bits(
            registry, ctx, "compound_ensemble_weighted", "ensemble",
            {key: 0.5 * proba["lightgbm"][key] + 0.3 * proba["xgboost"][key] + 0.2 * proba["catboost"][key] for key in proba["lightgbm"]},
        )
    if fitted and not _done(registry, "compound_ensemble_rank"):
        rank = {}
        for key in proba["lightgbm"]:
            stacked = np.stack([proba[name][key] for name in ("lightgbm", "xgboost", "catboost")], axis=0)
            order = stacked.argsort(axis=0).argsort(axis=0)
            rank[key] = order.mean(axis=0) / max(stacked.shape[0] - 1, 1)
        _record_bits(registry, ctx, "compound_ensemble_rank", "ensemble", rank)
    if not _done(registry, "compound_ensemble_oof_stack"):
        fold = GroupKFold(n_splits=3)
        oof = np.zeros_like(ctx["bits"], dtype=float)
        for train_index, test_index in fold.split(ctx["train_x"], groups=ctx["groups"]):
            partial = refit_bits(ctx["train_x"][train_index], ctx["bits"][train_index], "lightgbm")
            oof[test_index] = predict_bits(partial, ctx["train_x"][test_index])
        meta = [LogisticRegression(max_iter=300).fit(oof, ctx["bits"][:, column]) for column in range(3)]
        base = fitted.get("lightgbm") or _fit_bits(ctx, "lightgbm")
        out = {}
        for item in _items(ctx, "val", "compound"):
            base_p = predict_bits(base, _matrix(ctx, item, "compound"))
            out[item["id"]] = np.column_stack([positive_scores(model, base_p) for model in meta])
        _record_bits(registry, ctx, "compound_ensemble_oof_stack", "ensemble", out)
    if not _done(registry, "compound_ensemble_chains"):
        from itertools import permutations

        orders = list(permutations((0, 1, 2)))
        accumulated = None
        count = 0
        for order in orders:
            models = []
            current = ctx["train_x"]
            for index in order:
                model = make_estimator("logistic", 2).fit(current, ctx["bits"][:, index])
                models.append(model)
                current = np.column_stack([current, ctx["bits"][:, index]])
            out = {}
            for item in _items(ctx, "val", "compound"):
                current_x = _matrix(ctx, item, "compound")
                scores = np.zeros((len(current_x), 3))
                for model, index in zip(models, order):
                    score = positive_scores(model, current_x)
                    scores[:, index] = score
                    current_x = np.column_stack([current_x, (score >= 0.5).astype(float)])
                out[item["id"]] = scores
            if accumulated is None:
                accumulated = out
            else:
                accumulated = {key: accumulated[key] + out[key] for key in out}
            count += 1
        _record_bits(registry, ctx, "compound_ensemble_chains", "ensemble", {key: value / count for key, value in accumulated.items()})
    if not _done(registry, "compound_ensemble_catboost_mlp"):
        mlp, _history = fit_network(
            "mlp", ctx["train_x"].astype(np.float32), ctx["bits"].astype(np.float32),
            ctx["train_x"][:400].astype(np.float32), ctx["bits"][:400].astype(np.float32), True, "bce", epochs=6,
        )
        tree = proba.get("catboost")
        if tree is None:
            tree = _bit_proba(_fit_bits(ctx, "catboost"), ctx, "val")
        out = {}
        for item in _items(ctx, "val", "compound"):
            logits = predict_logits(mlp, _matrix(ctx, item, "compound").astype(np.float32))
            torch_p = 1.0 / (1.0 + np.exp(-logits))
            out[item["id"]] = 0.5 * (tree[item["id"]] + torch_p)
        _record_bits(registry, ctx, "compound_ensemble_catboost_mlp", "ensemble", out)

    seq_cache = {}
    for kind in ("tcn", "gru", "lstm", "transformer"):
        experiment_id = f"compound_ensemble_tree_{kind}"
        if _done(registry, experiment_id):
            continue
        model, _history = _fit_sequence_bits(ctx, kind)
        seq_cache[kind] = _sequence_val_proba(ctx, model)
        tree = proba.get("lightgbm")
        if tree is None:
            tree = _bit_proba(_fit_bits(ctx, "lightgbm"), ctx, "val")
            proba["lightgbm"] = tree
        _record_bits(registry, ctx, experiment_id, "ensemble", {key: 0.5 * (tree[key] + seq_cache[kind][key]) for key in tree})

    stage2 = {
        "lightgbm": proba.get("lightgbm") or _bit_proba(_fit_bits(ctx, "lightgbm"), ctx, "val"),
        "xgboost": proba.get("xgboost") or _bit_proba(_fit_bits(ctx, "xgboost"), ctx, "val"),
        "catboost": proba.get("catboost") or _bit_proba(_fit_bits(ctx, "catboost"), ctx, "val"),
    }
    pairs = [
        ("logistic", "lightgbm"),
        ("random_forest", "lightgbm"),
        ("extra_trees", "lightgbm"),
        ("hist_gradient_boosting", "lightgbm"),
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("catboost", "catboost"),
    ]
    any_fault = (ctx["names"] != "NONE").astype(int)
    for stage1_name, stage2_name in pairs:
        experiment_id = f"hierarchy_stage1_{stage1_name}_hard"
        if stage1_name == "lightgbm" and _done(registry, "hierarchy_lightgbm_hard"):
            continue
        if _done(registry, experiment_id):
            continue
        gate_model = make_estimator(stage1_name, 2).fit(ctx["train_x"], any_fault)
        gated = {}
        for item in _items(ctx, "val", "compound"):
            gate = positive_scores(gate_model, _matrix(ctx, item, "compound")) >= 0.5
            gated[item["id"]] = np.where(gate[:, None], stage2[stage2_name][item["id"]], 0.0)
        _record_bits(registry, ctx, experiment_id, "hierarchy", gated, cut=0.5)
    if not _done(registry, "hierarchy_stage1_mlp_hard"):
        mlp, _history = fit_network(
            "mlp", ctx["train_x"].astype(np.float32), any_fault, ctx["train_x"][:400].astype(np.float32), any_fault[:400],
            False, "ce", epochs=6, n_out=2,
        )
        head, _history = fit_network(
            "branched", ctx["train_x"].astype(np.float32), ctx["bits"].astype(np.float32),
            ctx["train_x"][:400].astype(np.float32), ctx["bits"][:400].astype(np.float32), True, "bce", epochs=6,
        )
        gated = {}
        for item in _items(ctx, "val", "compound"):
            matrix = _matrix(ctx, item, "compound").astype(np.float32)
            gate_logits = predict_logits(mlp, matrix)
            gate = gate_logits[:, 1] >= gate_logits[:, 0]
            bits = 1.0 / (1.0 + np.exp(-predict_logits(head, matrix)))
            gated[item["id"]] = np.where(gate[:, None], bits, 0.0)
        _record_bits(registry, ctx, "hierarchy_stage1_mlp_hard", "hierarchy", gated, cut=0.5)
    for kind in ("tcn", "gru"):
        experiment_id = f"hierarchy_stage1_{kind}_hard"
        if _done(registry, experiment_id):
            continue
        if kind not in seq_cache:
            model, _history = _fit_sequence_bits(ctx, kind)
            seq_cache[kind] = _sequence_val_proba(ctx, model)
        # Stage-1 uses the same sequence net's max bit probability as the fault gate.
        gated = {}
        tree = stage2["lightgbm"]
        for key, scores in seq_cache[kind].items():
            gate = scores.max(axis=1) >= 0.5
            gated[key] = np.where(gate[:, None], tree[key], 0.0)
        _record_bits(registry, ctx, experiment_id, "hierarchy", gated, cut=0.5)
    if not _done(registry, "hierarchy_stage2_fault_only"):
        fault_rows = ctx["bits"].sum(axis=1) > 0
        models = _fit_bits(ctx, "lightgbm", fault_rows)
        _record_bits(registry, ctx, "hierarchy_stage2_fault_only", "hierarchy", _bit_proba(models, ctx, "val"))
    if not _done(registry, "hierarchy_stage2_all_episodes"):
        models = fitted.get("lightgbm") or _fit_bits(ctx, "lightgbm")
        _record_bits(registry, ctx, "hierarchy_stage2_all_episodes", "hierarchy", _bit_proba(models, ctx, "val"))
    if not _done(registry, "hierarchy_joint_binary_multilabel"):
        target = np.column_stack([any_fault, ctx["bits"]]).astype(np.float32)
        model, _history = fit_network(
            "mlp", ctx["train_x"].astype(np.float32), target, ctx["train_x"][:400].astype(np.float32), target[:400], True, "bce", epochs=6,
        )
        out = {}
        for item in _items(ctx, "val", "compound"):
            probs = 1.0 / (1.0 + np.exp(-predict_logits(model, _matrix(ctx, item, "compound").astype(np.float32))))
            out[item["id"]] = np.where(probs[:, :1] >= 0.5, probs[:, 1:], 0.0)
        _record_bits(registry, ctx, "hierarchy_joint_binary_multilabel", "hierarchy", out, cut=0.5)
    if not _done(registry, "hierarchy_count_head"):
        count = ctx["bits"].sum(axis=1).astype(int)
        counter = make_estimator("lightgbm", 4).fit(ctx["train_x"], count)
        bits_model = fitted.get("lightgbm") or _fit_bits(ctx, "lightgbm")
        out = {}
        for item in _items(ctx, "val", "compound"):
            matrix = _matrix(ctx, item, "compound")
            predicted_count = counter.predict(matrix).astype(int)
            scores = predict_bits(bits_model, matrix)
            kept = np.zeros_like(scores)
            for row_index, row in enumerate(scores):
                chosen = np.argsort(row)[-max(int(predicted_count[row_index]), 0):]
                kept[row_index, chosen] = row[chosen]
            out[item["id"]] = kept
        _record_bits(registry, ctx, "hierarchy_count_head", "hierarchy", out, cut=0.5)
    if not _done(registry, "compound_ensemble_hierarchy"):
        # Average the hard logistic gate and the ungated lightgbm probabilities.
        gate_model = make_estimator("logistic", 2).fit(ctx["train_x"], any_fault)
        base = stage2["lightgbm"]
        out = {}
        for item in _items(ctx, "val", "compound"):
            gate = positive_scores(gate_model, _matrix(ctx, item, "compound"))
            out[item["id"]] = base[item["id"]] * (0.5 + 0.5 * gate[:, None])
        _record_bits(registry, ctx, "compound_ensemble_hierarchy", "ensemble", out)
    if not _done(registry, "compound_ensemble_normal_gates"):
        from sklearn.ensemble import IsolationForest

        normal = ctx["train_x"][ctx["names"] == "NONE"]
        forest = IsolationForest(n_estimators=40, random_state=0, n_jobs=1).fit(normal)
        cut = float(np.quantile(-forest.decision_function(normal), 0.95))
        base = stage2["lightgbm"]
        out = {}
        for item in _items(ctx, "val", "compound"):
            matrix = _matrix(ctx, item, "compound")
            anomaly = -forest.decision_function(matrix) >= cut
            out[item["id"]] = np.where(anomaly[:, None], base[item["id"]], 0.0)
        _record_bits(registry, ctx, "compound_ensemble_normal_gates", "ensemble", out, cut=0.5)


def _train_ae(kind, data):
    torch.manual_seed(0)
    device_data = torch.tensor(data, dtype=torch.float32)
    if kind == "dense":
        model = nn.Sequential(nn.Linear(data.shape[1], 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, data.shape[1]))
    elif kind == "denoising":
        model = nn.Sequential(nn.Linear(data.shape[1], 16), nn.ReLU(), nn.Linear(16, data.shape[1]))
    elif kind == "vae":
        model = None
    else:
        raise KeyError(kind)
    if kind == "vae":
        encoder = nn.Sequential(nn.Linear(data.shape[1], 16), nn.ReLU())
        mu = nn.Linear(16, 8)
        logvar = nn.Linear(16, 8)
        decoder = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, data.shape[1]))
        params = list(encoder.parameters()) + list(mu.parameters()) + list(logvar.parameters()) + list(decoder.parameters())
        optimizer = torch.optim.AdamW(params, lr=1e-3)
        for _epoch in range(12):
            optimizer.zero_grad()
            hidden = encoder(device_data)
            mean = mu(hidden)
            var = logvar(hidden).clamp(-8, 8)
            latent = mean + torch.randn_like(mean) * torch.exp(0.5 * var)
            restored = decoder(latent)
            loss = ((restored - device_data) ** 2).mean() + 0.001 * (-0.5 * (1 + var - mean.pow(2) - var.exp()).mean())
            loss.backward()
            optimizer.step()

        def score(matrix, encoder=encoder, mu=mu, decoder=decoder):
            with torch.no_grad():
                hidden = encoder(torch.tensor(matrix, dtype=torch.float32))
                restored = decoder(mu(hidden)).numpy()
            return ((matrix - restored) ** 2).mean(axis=1)

        return score
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _epoch in range(12):
        optimizer.zero_grad()
        noisy = device_data + (0.05 * torch.randn_like(device_data) if kind == "denoising" else 0)
        restored = model(noisy)
        loss = ((restored - device_data) ** 2).mean()
        loss.backward()
        optimizer.step()

    def score(matrix, model=model):
        with torch.no_grad():
            restored = model(torch.tensor(matrix, dtype=torch.float32)).numpy()
        return ((matrix - restored) ** 2).mean(axis=1)

    return score


def _train_sequence_ae(kind, sequences):
    torch.manual_seed(0)
    tensor = torch.tensor(sequences, dtype=torch.float32)
    if kind == "lstm":
        encoder = nn.LSTM(8, 16, batch_first=True)
        decoder = nn.LSTM(16, 16, batch_first=True)
        out = nn.Linear(16, 8)
        params = list(encoder.parameters()) + list(decoder.parameters()) + list(out.parameters())

        def restore(batch, encoder=encoder, decoder=decoder, out=out):
            _y, (hidden, _state) = encoder(batch)
            repeated = hidden[-1].unsqueeze(1).repeat(1, batch.shape[1], 1)
            decoded, _state = decoder(repeated)
            return out(decoded)
    else:
        net = nn.Sequential(
            nn.Conv1d(8, 16, 3, padding=1), nn.ReLU(), nn.Conv1d(16, 8, 3, padding=1), nn.ReLU(),
            nn.Conv1d(8, 16, 3, padding=1), nn.ReLU(), nn.Conv1d(16, 8, 3, padding=1),
        )
        params = list(net.parameters())

        def restore(batch, net=net):
            return net(batch.transpose(1, 2)).transpose(1, 2)

    optimizer = torch.optim.AdamW(params, lr=1e-3)
    for _epoch in range(6):
        optimizer.zero_grad()
        loss = ((restore(tensor) - tensor) ** 2).mean()
        loss.backward()
        optimizer.step()

    def score(seq):
        with torch.no_grad():
            restored = restore(torch.tensor(seq, dtype=torch.float32)).numpy()
        return ((seq - restored) ** 2).mean(axis=(1, 2))

    return score


def run_detectors(registry, ctx):
    expected = [
        f"anomaly_{kind}_autoencoder_{suffix}"
        for kind in ("dense", "denoising", "vae", "lstm", "tcn")
        for suffix in ("lgbm", "ensemble")
    ] + [
        f"anomaly_{kind}_{suffix}"
        for kind in ("persistence_ewma", "robust_z")
        for suffix in ("lgbm", "ensemble")
    ]
    if all(_done(registry, experiment_id) for experiment_id in expected):
        return
    normal = ctx["train_x"][ctx["names"] == "NONE"]
    base = _bit_proba(_fit_bits(ctx, "lightgbm"), ctx, "val")
    partner = _bit_proba(_fit_bits(ctx, "xgboost"), ctx, "val")
    ensemble = {key: 0.5 * (base[key] + partner[key]) for key in base}

    def gate(score_fn, cut, source):
        out = {}
        for item in _items(ctx, "val", "compound"):
            score = score_fn(item)
            out[item["id"]] = np.where((score >= cut)[:, None], source[item["id"]], 0.0)
        return out

    vector_specs = {}
    for kind in ("dense", "denoising", "vae"):
        vector_specs[kind] = _train_ae(kind, normal[:4000])
        train_score = vector_specs[kind](normal[:4000])
        vector_specs[kind + "_cut"] = float(np.quantile(train_score, 0.95))
    none_seq = []
    mean, std = ctx["seq_mean"], ctx["seq_std"]
    for item in ctx["packed"]:
        if item["split"] != "train" or item["y"] != "NONE" or item.get("seq") is None:
            continue
        take = item["seq"][:2]
        none_seq.append((take - mean) / std)
        if len(none_seq) >= 400:
            break
    none_seq = np.concatenate(none_seq).astype(np.float32) if none_seq else np.zeros((1, 20, 8), dtype=np.float32)
    seq_scorers = {}
    for kind in ("lstm", "tcn"):
        seq_scorers[kind] = _train_sequence_ae("lstm" if kind == "lstm" else "tcn", none_seq)
        seq_scorers[kind + "_cut"] = float(np.quantile(seq_scorers[kind](none_seq), 0.95))

    def vector_score(kind):
        def score(item, kind=kind):
            return vector_specs[kind](_matrix(ctx, item, "compound"))
        return score

    def seq_score(kind):
        def score(item, kind=kind):
            seq = (item["seq"] - mean) / std
            return seq_scorers[kind](seq.astype(np.float32))
        return score

    jobs = []
    for kind in ("dense", "denoising", "vae"):
        jobs.append((f"anomaly_{kind}_autoencoder", vector_score(kind), vector_specs[kind + "_cut"]))
    jobs.append(("anomaly_lstm_autoencoder", seq_score("lstm"), seq_scorers["lstm_cut"]))
    jobs.append(("anomaly_tcn_autoencoder", seq_score("tcn"), seq_scorers["tcn_cut"]))

    def persistence_score(item):
        voltage = item["x"][:, [0, 8, 16, 24]]
        scores = np.zeros(len(voltage))
        state = 0.0
        for index in range(1, len(voltage)):
            state = 0.8 * state + 0.2 * float(np.max(np.abs(voltage[index] - voltage[index - 1])))
            scores[index] = state
        return scores

    train_persistence = np.concatenate([persistence_score(item) for item in ctx["packed"] if item["split"] == "train" and item["y"] == "NONE"])
    jobs.append(("anomaly_persistence_ewma", persistence_score, float(np.quantile(train_persistence, 0.95))))
    median = np.median(normal, axis=0)
    mad = np.median(np.abs(normal - median), axis=0)
    scale = np.maximum(1.4826 * mad, 1e-6)

    def robust_score(item, median=median, scale=scale):
        matrix = _matrix(ctx, item, "compound")
        return np.max(np.abs((matrix - median) / scale), axis=1)

    jobs.append(("anomaly_robust_z", robust_score, 3.5))
    for experiment_id, score_fn, cut in jobs:
        for suffix, source in (("lgbm", base), ("ensemble", ensemble)):
            full_id = f"{experiment_id}_{suffix}"
            if _done(registry, full_id):
                continue
            _record_bits(registry, ctx, full_id, "anomaly_gate", gate(score_fn, cut, source), cut=0.5)


def run_calibration_and_imbalance(registry, ctx):
    if not any(not _done(registry, name) for name in (
        "calibration_platt", "calibration_isotonic", "calibration_temperature", "calibration_beta",
        "calibration_margin", "calibration_count_constraint", "calibration_abstention",
    )):
        pass
    else:
        fold = GroupKFold(n_splits=3)
        oof = np.zeros_like(ctx["bits"], dtype=float)
        for train_index, test_index in fold.split(ctx["train_x"], groups=ctx["groups"]):
            partial = refit_bits(ctx["train_x"][train_index], ctx["bits"][train_index])
            oof[test_index] = predict_bits(partial, ctx["train_x"][test_index])
        full = _bit_proba(_fit_bits(ctx, "lightgbm"), ctx, "val")
        raw = np.clip(oof, 1e-4, 1 - 1e-4)
        platt, isotonic, beta = [], [], []
        for column in range(3):
            platt.append(LogisticRegression(max_iter=200).fit(np.log(raw[:, column] / (1 - raw[:, column]))[:, None], ctx["bits"][:, column]))
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(raw[:, column], ctx["bits"][:, column])
            isotonic.append(iso)
            design = np.column_stack([np.log(raw[:, column]), np.log(1 - raw[:, column])])
            beta.append(LogisticRegression(max_iter=200).fit(design, ctx["bits"][:, column]))
        temperature = 1.0
        best_loss = None
        oof_logits = np.log(raw / (1 - raw))
        for candidate in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            prob = 1.0 / (1.0 + np.exp(-oof_logits / candidate))
            loss = -np.mean(ctx["bits"] * np.log(prob + 1e-8) + (1 - ctx["bits"]) * np.log(1 - prob + 1e-8))
            if best_loss is None or loss < best_loss:
                best_loss, temperature = loss, candidate

        def apply_rows(transform):
            out = {}
            for item_id, scores in full.items():
                out[item_id] = transform(np.clip(scores, 1e-4, 1 - 1e-4))
            return out

        def platt_transform(scores, platt=platt):
            logits = np.log(scores / (1 - scores))
            return np.column_stack([positive_scores(model, logits[:, column:column + 1]) for column, model in enumerate(platt)])

        def iso_transform(scores, isotonic=isotonic):
            return np.column_stack([model.predict(scores[:, column]) for column, model in enumerate(isotonic)])

        def beta_transform(scores, beta=beta):
            design = [np.column_stack([np.log(scores[:, column]), np.log(1 - scores[:, column])]) for column in range(3)]
            return np.column_stack([positive_scores(model, design[column]) for column, model in enumerate(beta)])

        def temperature_transform(scores, temperature=temperature):
            logits = np.log(scores / (1 - scores))
            return 1.0 / (1.0 + np.exp(-logits / temperature))

        for experiment_id, transform in (
            ("calibration_platt", platt_transform),
            ("calibration_isotonic", iso_transform),
            ("calibration_beta", beta_transform),
            ("calibration_temperature", temperature_transform),
        ):
            if not _done(registry, experiment_id):
                _record_bits(registry, ctx, experiment_id, "calibration", apply_rows(transform))
        if not _done(registry, "calibration_margin"):
            best, best_table = None, None
            items = list(_items(ctx, "val", "compound"))
            truth = [item["y"] for item in items]
            for cut in CUTS:
                for margin in (0.0, 0.1, 0.2):
                    pred = []
                    for item in items:
                        scores = full[item["id"]].copy()
                        scores[scores < cut + margin] = 0.0
                        pred.append(per_fault_persistence(scores, (cut, cut, cut), PERSIST))
                    table = summarize(truth, pred, EIGHT)
                    if best_table is None or table["macro_f1"] > best_table["macro_f1"]:
                        best = (cut, margin, pred)
                        best_table = table
            calls = {item["id"]: label for item, label in zip(items, best[2])}
            table, coverage = _table(ctx, "val", "compound", EIGHT, calls)

            def run(table=table, coverage=coverage, best=best):
                return table, {"coverage": coverage, "threshold": best[0], "margin": best[1]}

            run_recorded(registry, "calibration_margin", "calibration", "compound", ctx["feature"], ctx["window_s"], run)
        if not _done(registry, "calibration_count_constraint"):
            items = list(_items(ctx, "val", "compound"))
            truth = [item["y"] for item in items]
            best, best_table, best_pred = None, None, None
            for cap in (1, 2, 3):
                pred = []
                for item in items:
                    scores = full[item["id"]].copy()
                    kept = np.zeros_like(scores)
                    for row_index, row in enumerate(scores):
                        chosen = np.argsort(row)[-cap:]
                        kept[row_index, chosen] = row[chosen]
                    pred.append(per_fault_persistence(kept, (0.5, 0.5, 0.5), PERSIST))
                table = summarize(truth, pred, EIGHT)
                if best_table is None or table["macro_f1"] > best_table["macro_f1"]:
                    best, best_table, best_pred = cap, table, pred
            calls = {item["id"]: label for item, label in zip(items, best_pred)}
            table, coverage = _table(ctx, "val", "compound", EIGHT, calls)

            def run(table=table, coverage=coverage, best=best):
                return table, {"coverage": coverage, "max_faults": best}

            run_recorded(registry, "calibration_count_constraint", "calibration", "compound", ctx["feature"], ctx["window_s"], run)
        if not _done(registry, "calibration_abstention"):
            items = list(_items(ctx, "val", "compound"))
            kept_truth, kept_pred = [], []
            abstain = 0
            abstain_fault = 0
            for item in items:
                scores = full[item["id"]]
                uncertain = np.mean((scores.max(axis=1) > 0.4) & (scores.max(axis=1) < 0.6)) > 0.5
                if uncertain:
                    abstain += 1
                    abstain_fault += int(item["y"] != "NONE")
                    continue
                kept_truth.append(item["y"])
                kept_pred.append(per_fault_persistence(scores, (0.5, 0.5, 0.5), PERSIST))
            table = summarize(kept_truth, kept_pred, EIGHT) if kept_truth else summarize(["NONE"], ["NONE"], EIGHT)
            official = _official(ctx, "val", "compound") or 1

            def run(table=table, abstain=abstain, abstain_fault=abstain_fault, official=official):
                return table, {
                    "coverage": len(kept_truth) / official,
                    "abstain_count": abstain,
                    "abstain_rate": abstain / official,
                    "abstained_faults": abstain_fault,
                    "abstention_is_not_none": True,
                }

            run_recorded(registry, "calibration_abstention", "calibration", "compound", ctx["feature"], ctx["window_s"], run)

    if not _done(registry, "imbalance_undersample_none"):
        rng = np.random.default_rng(0)
        counts = {label: int(np.sum(ctx["names"] == label)) for label in EIGHT}
        fault_max = max(count for label, count in counts.items() if label != "NONE")
        none_index = np.flatnonzero(ctx["names"] == "NONE")
        keep_none = rng.choice(none_index, size=min(fault_max, len(none_index)), replace=False)
        keep_fault = np.flatnonzero(ctx["names"] != "NONE")
        mask = np.zeros(len(ctx["names"]), dtype=bool)
        mask[np.concatenate([keep_none, keep_fault])] = True
        _record_bits(registry, ctx, "imbalance_undersample_none", "imbalance", _bit_proba(_fit_bits(ctx, "lightgbm", mask), ctx, "val"))
    if not _done(registry, "imbalance_inverse_combination_weight"):
        counts = {label: max(int(np.sum(ctx["names"] == label)), 1) for label in np.unique(ctx["names"])}
        weights = np.asarray([1.0 / counts[label] for label in ctx["names"]], dtype=float)
        _record_bits(registry, ctx, "imbalance_inverse_combination_weight", "cost_sensitive", _bit_proba(_fit_bits(ctx, "lightgbm", sample_weight=weights), ctx, "val"))
    if not _done(registry, "imbalance_none_fp_penalty"):
        weights = np.ones(len(ctx["names"]))
        weights[ctx["names"] == "NONE"] = 3.0
        _record_bits(registry, ctx, "imbalance_none_fp_penalty", "cost_sensitive", _bit_proba(_fit_bits(ctx, "lightgbm", sample_weight=weights), ctx, "val"))
    if not _done(registry, "imbalance_pos_weight"):
        from lightgbm import LGBMClassifier

        models = []
        for column in range(3):
            positives = max(int(ctx["bits"][:, column].sum()), 1)
            model = LGBMClassifier(
                n_estimators=60, max_depth=6, scale_pos_weight=(len(ctx["bits"]) - positives) / positives,
                random_state=0, n_jobs=1, verbose=-1,
            )
            model.fit(ctx["train_x"], ctx["bits"][:, column])
            models.append(model)
        _record_bits(registry, ctx, "imbalance_pos_weight", "cost_sensitive", _bit_proba(models, ctx, "val"))
    if not _done(registry, "imbalance_episode_equal_weight"):
        _unique, counts = np.unique(ctx["groups"], return_counts=True)
        table = dict(zip(_unique, counts))
        weights = np.asarray([1.0 / table[group] for group in ctx["groups"]], dtype=float)
        _record_bits(registry, ctx, "imbalance_episode_equal_weight", "imbalance", _bit_proba(_fit_bits(ctx, "lightgbm", sample_weight=weights), ctx, "val"))
    if not _done(registry, "imbalance_window_cap_2"):
        raw, _names, bits, _groups = collect(ctx["packed"], "train", ctx["feature"], ctx["baseline"], ctx["columns"], "compound", 2)
        models = refit_bits(ctx["scaler"].transform(raw), bits.astype(int))
        _record_bits(registry, ctx, "imbalance_window_cap_2", "imbalance", _bit_proba(models, ctx, "val"))
    if not _done(registry, "imbalance_iterative_hard_negative"):
        weights = np.ones(len(ctx["train_x"]))
        for _round in range(2):
            fold = GroupKFold(n_splits=3)
            oof = np.zeros_like(ctx["bits"], dtype=float)
            for train_index, test_index in fold.split(ctx["train_x"], groups=ctx["groups"]):
                partial = refit_bits(ctx["train_x"][train_index], ctx["bits"][train_index], sample_weight=weights[train_index])
                oof[test_index] = predict_bits(partial, ctx["train_x"][test_index])
            hard = (ctx["bits"].sum(axis=1) == 0) & (oof.max(axis=1) > 0.6)
            weights = np.ones(len(ctx["train_x"]))
            weights[hard] = 3.0
        _record_bits(registry, ctx, "imbalance_iterative_hard_negative", "hard_negative", _bit_proba(_fit_bits(ctx, "lightgbm", sample_weight=weights), ctx, "val"))
    if not _done(registry, "imbalance_jitter_train_only"):
        rng = np.random.default_rng(0)
        noise = rng.normal(0, 0.02, size=ctx["train_x"].shape)
        source = np.vstack([ctx["train_x"], ctx["train_x"] + noise])
        target = np.vstack([ctx["bits"], ctx["bits"]])
        _record_bits(registry, ctx, "imbalance_jitter_train_only", "imbalance", _bit_proba(refit_bits(source, target), ctx, "val"))
    _block(
        registry, "imbalance_smote", "imbalance", "compound", ctx["feature"], ctx["window_s"],
        "imblearn이 설치되어 있지 않다. 실측 행을 복제한 random oversample과 잡음 증강만 실행했다.",
    )


def run_cell_optuna_analysis(registry, ctx):
    if not all(_done(registry, name) for name in ("cell_pool_max", "cell_pool_mean", "cell_pool_noisy_or", "cell_pool_learned")):
        raw32, names32, _bits32, groups32 = collect(ctx["packed"], "train", "F0", ctx["baseline"], None, "compound", 8)
        scaler32 = StandardScaler().fit(raw32)
        x = scaler32.transform(raw32)
        names_for_cells = names32
        groups_for_cells = groups32
        if x.shape[1] == 32:
            cell_x = x.reshape(-1, 4, 8).reshape(-1, 8)
            cell_y = np.repeat(encode(names_for_cells, EIGHT), 4)
            model = make_estimator("lightgbm", len(EIGHT)).fit(cell_x, cell_y)
            fold = GroupKFold(n_splits=3)
            oof = np.zeros((len(x), 4, len(EIGHT)))
            grouped = np.repeat(groups_for_cells, 4)
            # Learned pooling uses episode-grouped OOF cell probabilities.
            cell_oof = np.zeros((len(cell_x), len(EIGHT)))
            for train_index, test_index in fold.split(cell_x, cell_y, grouped):
                partial = make_estimator("lightgbm", len(EIGHT)).fit(cell_x[train_index], cell_y[train_index])
                cell_oof[test_index] = class_scores(partial, cell_x[test_index], len(EIGHT))
            meta = LogisticRegression(max_iter=300).fit(cell_oof.reshape(len(x), -1), encode(names_for_cells, EIGHT))

            def aggregate(item, how, scaler32=scaler32):
                matrix = scaler32.transform(item["x"])
                if matrix.shape[1] != 32:
                    raise RuntimeError("cell pool expects 32 features")
                probs = class_scores(model, matrix.reshape(-1, 8), len(EIGHT)).reshape(len(matrix), 4, len(EIGHT))
                if how == "max":
                    merged = probs.max(axis=1)
                elif how == "mean":
                    merged = probs.mean(axis=1)
                elif how == "noisy_or":
                    merged = 1.0 - np.prod(1.0 - probs, axis=1)
                else:
                    merged = class_scores(meta, probs.reshape(len(matrix), -1), len(EIGHT))
                merged = merged / np.maximum(merged.sum(axis=1, keepdims=True), 1e-8)
                return sticky_last([EIGHT[int(index)] for index in merged.argmax(axis=1)], 3)

            for how in ("max", "mean", "noisy_or", "learned"):
                experiment_id = f"cell_pool_{how}"
                if _done(registry, experiment_id):
                    continue
                calls = {item["id"]: aggregate(item, how) for item in _items(ctx, "val", "compound")}
                table, coverage = _table(ctx, "val", "compound", EIGHT, calls)

                def run(table=table, coverage=coverage, how=how):
                    return table, {"coverage": coverage, "pool": how, "pack_label_repeated_on_cells": True, "not_cell_localization": True}

                run_recorded(registry, experiment_id, "cell_pool", "compound", ctx["feature"], ctx["window_s"], run)
            del oof
        else:
            _block(registry, "cell_pool_max", "cell_pool", "compound", ctx["feature"], ctx["window_s"], "선택 특징이 32차원이 아니라 셀 8차원으로 나눌 수 없다.")

    def optuna_bits(trial):
        from lightgbm import LGBMClassifier

        models = []
        for column in range(3):
            model = LGBMClassifier(
                n_estimators=trial.suggest_int("n_estimators", 40, 100),
                max_depth=trial.suggest_int("max_depth", 3, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.05, 0.2),
                num_leaves=trial.suggest_int("num_leaves", 15, 31),
                class_weight="balanced",
                random_state=0,
                n_jobs=1,
                verbose=-1,
            )
            model.fit(ctx["train_x"], ctx["bits"][:, column])
            models.append(model)
        proba = _bit_proba(models, ctx, "val")
        _cut, table, _tried = _best_cut(proba, list(_items(ctx, "val", "compound")))
        return table["macro_f1"]

    if not _done(registry, "optuna_compound_lightgbm_bits"):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
        study.optimize(optuna_bits, n_trials=8, timeout=900, catch=(Exception,))
        write_json(ROOT / "results" / "optuna_compound.json", {"best": study.best_params if study.best_trial else None, "values": [trial.value for trial in study.trials]})
        if study.best_trial and study.best_trial.value is not None:
            from lightgbm import LGBMClassifier

            params = study.best_params
            models = []
            for column in range(3):
                model = LGBMClassifier(class_weight="balanced", random_state=0, n_jobs=1, verbose=-1, **params)
                model.fit(ctx["train_x"], ctx["bits"][:, column])
                models.append(model)
            _record_bits(registry, ctx, "optuna_compound_lightgbm_bits", "optuna", _bit_proba(models, ctx, "val"))
    if not _done(registry, "optuna_single_hist_gradient_boosting"):
        import optuna
        from sklearn.ensemble import HistGradientBoostingClassifier

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            model = HistGradientBoostingClassifier(
                max_iter=trial.suggest_int("max_iter", 30, 80),
                max_depth=trial.suggest_int("max_depth", 3, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.05, 0.2),
                random_state=0,
            )
            model.fit(ctx["single_x"], encode(ctx["single_names"], SINGLE))
            calls = _class_calls(model, ctx, "single", SINGLE)
            table, _coverage = _table(ctx, "val", "single", SINGLE, calls)
            return table["macro_f1"]

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
        study.optimize(objective, n_trials=8, timeout=900, catch=(Exception,))
        write_json(ROOT / "results" / "optuna_single.json", {"best": study.best_params if study.best_trial else None, "values": [trial.value for trial in study.trials]})
        if study.best_trial and study.best_trial.value is not None:
            model = HistGradientBoostingClassifier(random_state=0, **study.best_params)
            model.fit(ctx["single_x"], encode(ctx["single_names"], SINGLE))
            calls = _class_calls(model, ctx, "single", SINGLE)
            table, coverage = _table(ctx, "val", "single", SINGLE, calls)

            def run(table=table, coverage=coverage):
                return table, {"coverage": coverage, "params": study.best_params}

            run_recorded(registry, "optuna_single_hist_gradient_boosting", "optuna", "single", ctx["feature"], ctx["window_s"], run)

    if not _done(registry, "analysis_tree_importance"):
        from sklearn.ensemble import ExtraTreesClassifier

        forest = ExtraTreesClassifier(n_estimators=40, max_depth=8, random_state=0, n_jobs=1)
        forest.fit(ctx["train_x"], encode(ctx["names"], EIGHT))
        names = list(NAMES) if ctx["feature"] == "F0" and ctx["train_x"].shape[1] == 32 else [f"f{i}" for i in range(ctx["train_x"].shape[1])]
        order = np.argsort(forest.feature_importances_)[::-1]
        write_json(ROOT / "results" / "analysis" / "tree_importance.json", {"names": [names[index] for index in order], "values": forest.feature_importances_[order].tolist()})
        _block_completed(registry, "analysis_tree_importance", "analysis", ctx)
    if not _done(registry, "analysis_permutation_importance"):
        from sklearn.inspection import permutation_importance

        model = make_estimator("lightgbm", len(EIGHT)).fit(ctx["train_x"], encode(ctx["names"], EIGHT))
        sample = min(400, len(ctx["train_x"]))
        result = permutation_importance(model, ctx["train_x"][:sample], encode(ctx["names"], EIGHT)[:sample], n_repeats=3, random_state=0, n_jobs=1)
        write_json(ROOT / "results" / "analysis" / "permutation_importance.json", {"values": result.importances_mean.tolist()})
        _block_completed(registry, "analysis_permutation_importance", "analysis", ctx)
    if not _done(registry, "analysis_shap"):
        try:
            import shap

            model = make_estimator("lightgbm", 2).fit(ctx["train_x"], ctx["bits"][:, 0])
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(ctx["train_x"][:120])
            array = values[1] if isinstance(values, list) else values
            write_json(ROOT / "results" / "analysis" / "shap.json", {"mean_abs": np.mean(np.abs(array), axis=0).tolist(), "samples": int(array.shape[0])})
            _block_completed(registry, "analysis_shap", "analysis", ctx)
        except Exception as exc:
            _block(registry, "analysis_shap", "analysis", "compound", ctx["feature"], ctx["window_s"], f"{type(exc).__name__}: {exc}")
    _embeddings(registry, ctx)
    _false_positive_audit(registry, ctx)


def _block_completed(registry, experiment_id, family, ctx):
    if _done(registry, experiment_id):
        return
    registry.add(metric_row(experiment_id, family, "compound", ctx["feature"], ctx["window_s"], "COMPLETED", 0, {}, "", ""))
    write_json(ROOT / "results" / "validation" / f"{experiment_id}.json", {"status": "COMPLETED", "metrics": {}, "extra": {"diagnostic": True}})
    print("done", experiment_id, flush=True)


def _embeddings(registry, ctx):
    if all(_done(registry, name) for name in ("analysis_pca", "analysis_tsne", "analysis_umap")):
        return
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    sample = ctx["train_x"][:700]
    labels = ctx["names"][:700]
    pca = PCA(n_components=2, random_state=0).fit_transform(sample)
    tsne = TSNE(n_components=2, random_state=0, perplexity=30, init="pca").fit_transform(sample)
    payload = {"labels": labels.tolist(), "pca": pca.tolist(), "tsne": tsne.tolist()}
    if not _done(registry, "analysis_umap"):
        try:
            import umap

            payload["umap"] = umap.UMAP(n_components=2, random_state=0, n_jobs=1).fit_transform(sample).tolist()
            write_json(ROOT / "results" / "analysis" / "embeddings.json", payload)
            _block_completed(registry, "analysis_umap", "analysis", ctx)
        except Exception as exc:
            write_json(ROOT / "results" / "analysis" / "embeddings.json", payload)
            _block(registry, "analysis_umap", "analysis", "compound", ctx["feature"], ctx["window_s"], f"{type(exc).__name__}: {exc}")
    else:
        write_json(ROOT / "results" / "analysis" / "embeddings.json", payload)
    _block_completed(registry, "analysis_pca", "analysis", ctx)
    _block_completed(registry, "analysis_tsne", "analysis", ctx)


def _false_positive_audit(registry, ctx):
    if (ROOT / "results" / "analysis" / "false_positive_val.json").exists() and _done(registry, "analysis_false_positive_validation"):
        return
    models = _fit_bits(ctx, "lightgbm")
    proba = _bit_proba(models, ctx, "val")
    cut, _table_at, _tried = _best_cut(proba, list(_items(ctx, "val", "compound")))
    rows = []
    for item in _items(ctx, "val", "compound"):
        prediction = per_fault_persistence(proba[item["id"]], (cut, cut, cut), PERSIST)
        if item["y"] == prediction:
            continue
        rows.append({
            "episode_id": item["id"],
            "truth": item["y"],
            "prediction": prediction,
            "same_cell": len(set(cell for cell in item.get("onset_cells") or [] if cell)) <= 1 and item["y"] not in SINGLE,
            "duration_s": item.get("duration_s"),
        })
    write_json(ROOT / "results" / "analysis" / "false_positive_val.json", {"threshold": cut, "errors": rows, "split": "validation"})
    if not _done(registry, "analysis_false_positive_validation"):
        _block_completed(registry, "analysis_false_positive_validation", "analysis", ctx)


def _main_running() -> bool:
    command = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Select-Object -ExpandProperty CommandLine"
    )
    try:
        output = subprocess.check_output(["powershell", "-NoProfile", "-Command", command], text=True, errors="ignore")
    except Exception:
        return False
    return any("run_v3.py" in line and "run_v3_remaining.py" not in line for line in output.splitlines())


def _saved_threshold(experiment_id: str) -> float:
    path = ROOT / "results" / "validation" / f"{experiment_id}.json"
    if not path.exists():
        return 0.5
    extra = json.loads(path.read_text(encoding="utf-8")).get("extra") or {}
    try:
        return float(extra.get("threshold", 0.5))
    except (TypeError, ValueError):
        return 0.5


def _fault_recall(metrics: dict, labels) -> float:
    per = metrics.get("per_class") or {}
    recalls = []
    for label in labels:
        if label == "NONE":
            continue
        item = per.get(label) or {}
        if item.get("support"):
            recalls.append(float(item.get("recall") or 0.0))
    return float(np.mean(recalls)) if recalls else 0.0


def nominate(registry: Registry) -> dict:
    chosen = {}
    for task, labels in (("single", SINGLE), ("compound", EIGHT)):
        pool = []
        for row in registry.rows.values():
            if row["status"] != "COMPLETED" or row["task"] != task or row["macro_f1"] in ("", None):
                continue
            if row["family"] in {"feature", "analysis", "section"} or str(row["experiment_id"]).endswith("posthoc"):
                continue
            path = ROOT / "results" / "validation" / f"{row['experiment_id']}.json"
            metrics = {}
            if path.exists():
                metrics = json.loads(path.read_text(encoding="utf-8")).get("metrics") or {}
            recall = _fault_recall(metrics, labels)
            if metrics.get("per_class") and recall <= 0:
                continue
            pool.append({
                "experiment_id": row["experiment_id"],
                "family": row["family"],
                "macro_f1": float(row["macro_f1"]),
                "accuracy": float(row["accuracy"] or 0),
                "none_false_alarm_rate": float(row["none_false_alarm_rate"] or 1),
                "fault_recall": recall,
            })
        if not pool:
            chosen[task] = {}
            continue
        alive = [item for item in pool if item["macro_f1"] >= 0.1] or pool
        chosen[task] = {
            "best_f1": max(pool, key=lambda item: item["macro_f1"]),
            "min_false_alarm": min(alive, key=lambda item: (item["none_false_alarm_rate"], -item["macro_f1"])),
            "balanced": max(pool, key=lambda item: item["macro_f1"] - 0.5 * item["none_false_alarm_rate"]),
        }
    return chosen


def _test_calls_for(ctx, experiment_id: str, task: str):
    labels = SINGLE if task == "single" else EIGHT
    threshold = _saved_threshold(experiment_id)
    if "_multiclass_" in experiment_id:
        name = experiment_id.split("_multiclass_")[-1]
        features = ctx["single_x"] if task == "single" else ctx["train_x"]
        names = ctx["single_names"] if task == "single" else ctx["names"]
        model = make_estimator(name, len(labels)).fit(features, encode(names, labels))
        return _class_calls(model, ctx, task, labels, "test"), model
    averages = {
        "compound_ensemble_lgbm_xgb": (("lightgbm", 0.5), ("xgboost", 0.5)),
        "compound_ensemble_lgbm_catboost": (("lightgbm", 0.5), ("catboost", 0.5)),
        "compound_ensemble_et_lgbm": (("extra_trees", 0.5), ("lightgbm", 0.5)),
        "compound_ensemble_weighted": (("lightgbm", 0.5), ("xgboost", 0.3), ("catboost", 0.2)),
    }
    if experiment_id in averages or experiment_id.startswith("compound_bits_"):
        names = [experiment_id.replace("compound_bits_", "")] if experiment_id.startswith("compound_bits_") else [name for name, _weight in averages[experiment_id]]
        fitted = {name: _fit_bits(ctx, name) for name in names}
        combined = None
        weights = [1.0] if experiment_id.startswith("compound_bits_") else [weight for _name, weight in averages[experiment_id]]
        for weight, name in zip(weights, names):
            proba = _bit_proba(fitted[name], ctx, "test")
            scaled = {key: weight * value for key, value in proba.items()}
            combined = scaled if combined is None else {key: combined[key] + scaled[key] for key in scaled}
        items = list(_items(ctx, "test", "compound"))
        return _calls_from_proba(combined, items, threshold), fitted
    if experiment_id.startswith("single_ensemble_"):
        names = ["logistic", "hist_gradient_boosting", "lightgbm", "catboost", "extra_trees"]
        if "hgb_logistic" in experiment_id:
            names = ["hist_gradient_boosting", "logistic"]
        elif "lgbm_catboost" in experiment_id:
            names = ["lightgbm", "catboost"]
        elif experiment_id.endswith("weighted_voting") or experiment_id.endswith("oof_stack"):
            names = ["logistic", "extra_trees", "lightgbm"]
        y = encode(ctx["single_names"], SINGLE)
        fitted = {name: make_estimator(name, len(SINGLE)).fit(ctx["single_x"], y) for name in names}
        return _average_class_calls(list(fitted.values()), ctx, "single", SINGLE, split="test"), fitted
    if experiment_id.startswith("temporal_"):
        rule = experiment_id.replace("temporal_", "")
        plan_path = ROOT / "configs" / "frozen_test_plan.json"
        cuts = (threshold, threshold, threshold)
        if plan_path.exists():
            plan_cut = json.loads(plan_path.read_text(encoding="utf-8")).get("thresholds") or list(cuts)
            cuts = tuple(float(value) for value in plan_cut)
        models = _fit_bits(ctx, "lightgbm")
        proba = _bit_proba(models, ctx, "test")
        calls = {}
        for item in _items(ctx, "test", "compound"):
            matrix = proba[item["id"]]
            if rule in {"immediate", "sticky_2", "sticky_3", "sticky_5", "sticky_7"}:
                persistence = {"immediate": 1, "sticky_2": 2, "sticky_3": 3, "sticky_5": 5, "sticky_7": 7}[rule]
                calls[item["id"]] = per_fault_persistence(matrix, cuts, (persistence, persistence, persistence))
            elif rule == "k3_of_5":
                from replay.rules import bit_calls, k_of_n
                calls[item["id"]] = k_of_n(bit_calls(matrix, cuts), 3, 5)
            elif rule == "first_stable":
                from replay.rules import bit_calls, first_stable
                calls[item["id"]] = first_stable(bit_calls(matrix, cuts), 3)
            elif rule == "hysteresis":
                from replay.rules import hysteresis_bits
                calls[item["id"]] = hysteresis_bits(matrix, 0.6, 0.4)
            elif rule == "ewma":
                from replay.rules import ewma_bits
                calls[item["id"]] = ewma_bits(matrix, 0.3, 0.5, 3)
            elif rule == "cusum":
                from replay.rules import cusum_bits
                calls[item["id"]] = cusum_bits(matrix)
            else:
                calls[item["id"]] = per_fault_persistence(matrix, cuts, PERSIST)
        return calls, models
    if experiment_id in {"hierarchy_lightgbm_hard", "hierarchy_lightgbm_soft"}:
        stage1 = make_estimator("lightgbm", 2).fit(ctx["train_x"], (ctx["names"] != "NONE").astype(int))
        models = _fit_bits(ctx, "lightgbm")
        calls = {}
        for item in _items(ctx, "test", "compound"):
            matrix = _matrix(ctx, item, "compound")
            gate = positive_scores(stage1, matrix)
            scores = predict_bits(models, matrix)
            scores = scores * gate[:, None] if experiment_id.endswith("soft") else np.where(gate[:, None] >= 0.5, scores, 0.0)
            calls[item["id"]] = per_fault_persistence(scores, (threshold, threshold, threshold), PERSIST)
        return calls, models
    if experiment_id == "compound_hard_negative_lightgbm":
        fold = GroupKFold(n_splits=3)
        oof = np.zeros_like(ctx["bits"], dtype=float)
        for train_index, test_index in fold.split(ctx["train_x"], groups=ctx["groups"]):
            partial = refit_bits(ctx["train_x"][train_index], ctx["bits"][train_index])
            oof[test_index] = predict_bits(partial, ctx["train_x"][test_index])
        weights = np.ones(len(ctx["train_x"]))
        weights[(ctx["bits"].sum(axis=1) == 0) & (oof.max(axis=1) > 0.6)] = 3.0
        models = refit_bits(ctx["train_x"], ctx["bits"], sample_weight=weights)
        proba = _bit_proba(models, ctx, "test")
        return _calls_from_proba(proba, list(_items(ctx, "test", "compound")), _plan_cuts()), models
    if experiment_id.startswith("anomaly_"):
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.svm import OneClassSVM

        normal = ctx["train_x"][ctx["names"] == "NONE"]
        models = _fit_bits(ctx, "lightgbm")
        name = experiment_id.replace("anomaly_", "")
        if name == "ridge":
            fitted = [Ridge(alpha=1.0).fit(np.delete(normal, column, axis=1), normal[:, column]) for column in range(min(4, normal.shape[1]))]

            def score(matrix, fitted=fitted):
                residual = [np.abs(matrix[:, column] - model.predict(np.delete(matrix, column, axis=1))) for column, model in enumerate(fitted)]
                return np.vstack(residual).max(axis=0)
        elif name == "pca":
            pca = PCA(n_components=min(8, normal.shape[1]), random_state=0).fit(normal)

            def score(matrix, pca=pca):
                restored = pca.inverse_transform(pca.transform(matrix))
                return ((matrix - restored) ** 2).mean(axis=1)
        elif name == "isolation_forest":
            forest = IsolationForest(n_estimators=50, random_state=0, n_jobs=1).fit(normal)

            def score(matrix, forest=forest):
                return -forest.decision_function(matrix)
        elif name == "one_class_svm":
            svm = OneClassSVM(gamma="scale", nu=0.1).fit(normal[:2000])

            def score(matrix, svm=svm):
                return -svm.decision_function(matrix)
        elif name == "lof":
            lof = LocalOutlierFactor(n_neighbors=15, novelty=True).fit(normal)

            def score(matrix, lof=lof):
                return -lof.decision_function(matrix)
        else:
            return None, None
        cut = float(np.quantile(score(normal), 0.95))
        calls = {}
        for item in _items(ctx, "test", "compound"):
            matrix = _matrix(ctx, item, "compound")
            gated = np.where((score(matrix) >= cut)[:, None], predict_bits(models, matrix), 0.0)
            calls[item["id"]] = per_fault_persistence(gated, _plan_cuts(), PERSIST)
        return calls, models
    if experiment_id.startswith("single_torch_seq_"):
        kind = experiment_id.replace("single_torch_seq_", "")
        rows, targets = [], []
        for item in ctx["packed"]:
            if item["split"] != "train" or item.get("seq") is None or item["y"] not in SINGLE:
                continue
            keep = [index for index, row in enumerate(item["bits"]) if row[0] >= 0 and class_from_bits(row) in SINGLE]
            if not keep:
                continue
            chosen = np.asarray(keep)
            if len(chosen) > 4:
                chosen = chosen[np.linspace(0, len(chosen) - 1, 4).astype(int)]
            rows.append((item["seq"][chosen] - ctx["seq_mean"]) / ctx["seq_std"])
            targets.extend(class_from_bits(item["bits"][index]) for index in chosen)
        source = np.concatenate(rows).astype(np.float32)
        target = encode(targets, SINGLE)
        model, _history = fit_network(kind, source, target, source[:256], target[:256], False, "ce", epochs=6, n_out=len(SINGLE))
        calls = {}
        for item in _items(ctx, "test", "single"):
            seq = ((item["seq"] - ctx["seq_mean"]) / ctx["seq_std"]).astype(np.float32)
            logits = predict_logits(model, seq)
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            calls[item["id"]] = sticky_last([SINGLE[int(index)] for index in probs.argmax(axis=1)], 3)
        return calls, model
    if experiment_id in {"optuna_compound_lightgbm_bits", "optuna_single_hist_gradient_boosting"}:
        return None, None
    return None, None


def score_finalists(registry: Registry, ctx):
    summary_path = ROOT / "results" / "test" / "finalist_summary.json"
    if summary_path.exists():
        print("finalist test already frozen", flush=True)
        return
    chosen = nominate(registry)
    write_json(ROOT / "configs" / "frozen_finalists.json", chosen)
    rows = []
    for task, roles in chosen.items():
        labels = SINGLE if task == "single" else EIGHT
        for role, info in roles.items():
            experiment_id = info["experiment_id"]
            try:
                calls, _model = _test_calls_for(ctx, experiment_id, task)
            except Exception as exc:
                rows.append({"task": task, "role": role, "experiment_id": experiment_id, "test_status": "FAILED_WITH_ERROR", "error": f"{type(exc).__name__}: {exc}"})
                print("finalist fail", experiment_id, exc, flush=True)
                continue
            if calls is None:
                rows.append({
                    "task": task, "role": role, "experiment_id": experiment_id, "test_status": "VALIDATION_ONLY",
                    "validation_macro_f1": info["macro_f1"], "validation_false_alarm_rate": info["none_false_alarm_rate"],
                })
                continue
            table, coverage = _table(ctx, "test", task, labels, calls)
            pred_path = ROOT / "results" / "predictions" / f"{task}_{role}.csv"
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            with pred_path.open("w", encoding="utf-8", newline="") as handle:
                import csv
                writer = csv.DictWriter(handle, fieldnames=["episode_id", "truth", "prediction"])
                writer.writeheader()
                for item in _items(ctx, "test", task):
                    if item["id"] in calls:
                        writer.writerow({"episode_id": item["id"], "truth": item["y"], "prediction": calls[item["id"]]})
            rows.append({
                "task": task, "role": role, "experiment_id": experiment_id, "test_status": "COMPLETED",
                "macro_f1": table["macro_f1"], "accuracy": table["accuracy"],
                "none_false_alarms": table["none_false_alarms"], "none_support": table["none_support"],
                "label_macro_f1": table["label_macro_f1"], "coverage": coverage, "n": table["n"],
                "per_class": table["per_class"], "label_metrics": table["label_metrics"],
            })
            print(f"test {experiment_id} f1={table['macro_f1']} fa={table['none_false_alarms']}/{table['none_support']}", flush=True)
    write_json(summary_path, {"rows": rows, "selected_on": "validation", "test_opened_after_selection": True})


def wait_for_cache():
    cache = ROOT / "results" / "cache" / "selected.joblib"
    while _main_running():
        print("wait for the first pass", flush=True)
        time.sleep(60)
    if not cache.exists():
        raise SystemExit("the first pass stopped before writing the window cache")


def prepare_sequences(ctx):
    rows = []
    for item in ctx["packed"]:
        if item["split"] != "train" or item.get("seq") is None:
            continue
        rows.append(item["seq"].reshape(-1, 8))
    stacked = np.vstack(rows)
    ctx["seq_mean"] = stacked.mean(axis=0)
    ctx["seq_std"] = np.clip(stacked.std(axis=0), 1e-6, None)


def main():
    wait_for_cache()
    started = time.perf_counter()
    disk_before = shutil.disk_usage("D:\\").free
    ctx = _context()
    prepare_sequences(ctx)
    registry = Registry(ROOT / "results" / "experiment_registry.csv")
    print("remaining start", ctx["feature"], ctx["window_s"], flush=True)
    import traceback

    for fn in (
        run_team, run_single_special, run_compound_special, run_detectors,
        run_calibration_and_imbalance, run_cell_optuna_analysis,
    ):
        try:
            fn(registry, ctx)
        except Exception as exc:
            print("fail section", fn.__name__, type(exc).__name__, exc, flush=True)
            traceback.print_exc()
            registry.add(metric_row(
                f"section_{fn.__name__}", "section", "compound", ctx["feature"], ctx["window_s"],
                "FAILED_WITH_ERROR", 0, {}, "", f"{type(exc).__name__}: {exc}",
            ))
    try:
        score_finalists(registry, ctx)
    except Exception as exc:
        print("fail section score_finalists", type(exc).__name__, exc, flush=True)
        traceback.print_exc()
    from training.publish import publish

    publish(registry, ctx, time.perf_counter() - started, disk_before)
    print("remaining finished", flush=True)
