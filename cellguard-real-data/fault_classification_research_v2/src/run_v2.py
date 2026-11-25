"""Causal sliding-window comparison for single-fault and 8-class fault labels.

The official test split is scored only after validation chooses the window,
the model, and the persistence rule. Residual coefficients and saved team
weights are not in the mlops tree, so those features are not filled with zeros.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_features.windows import NAMES, iter_windows  # noqa: E402
from common.dataset import stream_episodes  # noqa: E402

FAULTS = ("ESR", "HEAT", "LEAK")
EIGHT = ("NONE", "ESR", "HEAT", "LEAK", "ESR+HEAT", "ESR+LEAK", "HEAT+LEAK", "ESR+HEAT+LEAK")
SINGLE = ("NONE", "ESR", "LEAK", "HEAT")
SEED = 0


def class_from_bits(bits) -> str:
    active = [fault for fault, bit in zip(FAULTS, bits) if int(bit)]
    return "NONE" if not active else "+".join(active)


def bits_from_class(name: str) -> tuple[int, int, int]:
    parts = set() if name == "NONE" else set(name.split("+"))
    return tuple(int(fault in parts) for fault in FAULTS)


def bits_at(episode: dict, t_end: float):
    if not episode["onsets"]:
        if episode["y"] == "NONE":
            return (0, 0, 0)
        return None
    active = {item["fault"] for item in episode["onsets"] if item["t"] <= t_end + 0.5}
    return tuple(int(fault in active) for fault in FAULTS)


def collect(episodes: dict, window_s: float, stride_s: float = 1.0):
    packed = {}
    for eid, episode in episodes.items():
        times, rows, bits = [], [], []
        for t_end, vector in iter_windows(episode, window_s, stride_s):
            label = bits_at(episode, t_end)
            times.append(t_end)
            rows.append(vector)
            bits.append(label if label is not None else (-1, -1, -1))
        if not rows:
            continue
        packed[eid] = {
            "split": episode["split"],
            "y": episode["y"],
            "t": np.asarray(times),
            "x": np.vstack(rows),
            "bits": np.asarray(bits, dtype=np.int8),
            "known": np.asarray([row[0] >= 0 for row in bits]),
        }
    return packed


def stack(packed, split: str, cap: int | None, classes: tuple[str, ...] | None):
    xs, ys = [], []
    for item in packed.values():
        if item["split"] != split or not item["known"].any():
            continue
        if classes is not None and item["y"] not in classes:
            continue
        mask = item["known"]
        x = item["x"][mask]
        y = [class_from_bits(row) for row in item["bits"][mask]]
        if classes is not None:
            keep = [name in classes for name in y]
            x = x[np.asarray(keep)]
            y = [name for name, ok in zip(y, keep) if ok]
        if cap is not None and len(x) > cap:
            index = np.linspace(0, len(x) - 1, cap).astype(int)
            x = x[index]
            y = [y[i] for i in index]
        if len(x):
            xs.append(x)
            ys.extend(y)
    if not xs:
        raise RuntimeError(f"no windows for {split}")
    return np.vstack(xs), np.asarray(ys)


def episode_calls(packed, model, scaler, labels, persistence: int, thresholds=None):
    """Return episode ids, truths, predictions for one split. Persistence is consecutive windows."""
    ids, truth, pred = [], [], []
    label_index = {name: i for i, name in enumerate(labels)}
    for eid, item in packed.items():
        x = scaler.transform(item["x"])
        if thresholds is None:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(x)
                order = np.zeros((len(x), len(labels)))
                classes = list(model.classes_)
                if classes and isinstance(classes[0], (int, np.integer)):
                    for col, cls in enumerate(classes):
                        order[:, int(cls)] = proba[:, col]
                else:
                    for col, cls in enumerate(classes):
                        if cls in label_index:
                            order[:, label_index[cls]] = proba[:, col]
                calls = np.asarray(labels)[order.argmax(axis=1)]
            else:
                calls = np.asarray(model.predict(x)).astype(str)
            chosen = "NONE"
            run = 1
            for index in range(len(calls)):
                if index and calls[index] == calls[index - 1]:
                    run += 1
                else:
                    run = 1
                if run >= persistence and calls[index] != "NONE":
                    chosen = str(calls[index])
            if chosen == "NONE":
                chosen = "NONE"
        else:
            columns = []
            for estimator in model.estimators_:
                proba = estimator.predict_proba(x)
                columns.append(proba[:, list(estimator.classes_).index(1)])
            proba = np.column_stack(columns)
            fired = np.zeros(3, dtype=int)
            run = np.zeros(3, dtype=int)
            for row in proba >= np.asarray(thresholds):
                run = np.where(row, run + 1, 0)
                fired = np.maximum(fired, (run >= persistence).astype(int))
            chosen = class_from_bits(fired)
        ids.append(eid)
        truth.append(item["y"])
        pred.append(chosen)
    return ids, truth, pred


def metrics(truth, pred, labels):
    truth = np.asarray(truth)
    pred = np.asarray(pred)
    per = {}
    for label in labels:
        support = int(np.sum(truth == label))
        correct = int(np.sum((truth == label) & (pred == label)))
        tp = correct
        fp = int(np.sum((truth != label) & (pred == label)))
        per[label] = {
            "support": support,
            "correct": correct,
            "recall": float(tp / support) if support else None,
            "precision": float(tp / (tp + fp)) if tp + fp else None,
        }
    label_recall = {}
    for fault in FAULTS:
        yt = np.array([bits_from_class(name)[FAULTS.index(fault)] for name in truth])
        yp = np.array([bits_from_class(name)[FAULTS.index(fault)] for name in pred])
        support = int(yt.sum())
        label_recall[fault] = {
            "support": support,
            "correct": int(((yt == 1) & (yp == 1)).sum()),
            "recall": float(((yt == 1) & (yp == 1)).sum() / support) if support else None,
        }
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=list(labels), average="macro", zero_division=0)),
        "none_false_alarms": int(np.sum((truth == "NONE") & (pred != "NONE"))),
        "none_support": int(np.sum(truth == "NONE")),
        "per_class": per,
        "label_recall": label_recall,
        "confusion": confusion_matrix(truth, pred, labels=list(labels)).tolist(),
        "n": int(len(truth)),
    }


def fit_logistic(x, y):
    model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=SEED)
    model.fit(x, y)
    return model


def fit_trees(kind, x, y, seed=SEED):
    if kind == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=120, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=1)
    elif kind == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(max_iter=100, max_depth=6, random_state=seed)
    elif kind == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1)
    else:
        raise KeyError(kind)
    model.fit(x, y)
    return model


def fit_torch(x_train, y_train, x_val, y_val, labels, packed_val, scaler, seed=SEED):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    encoded = {label: index for index, label in enumerate(labels)}
    yt = torch.tensor([encoded[label] for label in y_train], dtype=torch.long)
    xv_true = [item["y"] for item in packed_val.values()]
    net = nn.Sequential(nn.Linear(x_train.shape[1], 32), nn.ReLU(), nn.Linear(32, len(labels)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(x_train, dtype=torch.float32)
    curve = []
    best_state, best_score, wait = None, -1.0, 0
    for epoch in range(1, 41):
        net.train()
        order = torch.randperm(len(xt))
        total = 0.0
        for start in range(0, len(xt), 256):
            batch = order[start:start + 256]
            opt.zero_grad()
            loss = loss_fn(net(xt[batch]), yt[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(batch)
        net.eval()
        with torch.no_grad():
            logits = net(torch.tensor(x_val, dtype=torch.float32)).numpy()
        # validation episode score uses the same head via a thin wrapper
        class Wrap:
            classes_ = np.arange(len(labels))
            def predict_proba(self, _x):
                return 1 / (1 + np.exp(-logits)) if False else _softmax(logits)
        # The wrapper above ignores new x. Score the provided val matrix only when it matches.
        pred = np.asarray(labels)[_softmax(logits).argmax(axis=1)]
        # Window-level F1 is not the selection metric. Episode metric is computed by the caller
        # after training. Here we track window macro F1 for the curve and early stop on it,
        # then the caller rescores episodes.
        score = float(f1_score(y_val, pred, labels=list(labels), average="macro", zero_division=0))
        curve.append({"epoch": epoch, "train_loss": total / len(xt), "val_window_macro_f1": score})
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 8:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, curve, labels


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class TorchHead:
    def __init__(self, net, labels):
        self.net = net
        self.classes_ = list(labels)

    def predict_proba(self, x):
        import torch
        self.net.eval()
        with torch.no_grad():
            logits = self.net(torch.tensor(np.asarray(x), dtype=torch.float32)).numpy()
        return _softmax(logits)


def subset(packed, classes):
    return {eid: item for eid, item in packed.items() if item["y"] in classes}


def score_split(packed, split, model, scaler, labels, persistence):
    chosen = {eid: item for eid, item in packed.items() if item["split"] == split}
    _ids, truth, pred = episode_calls(chosen, model, scaler, labels, persistence)
    return metrics(truth, pred, labels), list(zip(_ids, truth, pred))


def alignment_report(nano_pairs, pulses):
    report = {"pairs": len(nano_pairs), "loaded_pulses": len(pulses), "loaded_utc_present": 0}
    if len(nano_pairs) < 20:
        report["status"] = "INSUFFICIENT_PAIRS"
        return report
    nano = np.asarray([row[0] for row in nano_pairs], dtype=np.float64)
    clock = np.asarray([row[1] for row in nano_pairs], dtype=np.float64)
    order = np.argsort(nano)
    nano, clock = nano[order], clock[order]
    slope, intercept = np.polyfit(nano, clock, 1)
    resid = clock - (slope * nano + intercept)
    report.update({
        "slope_seconds_per_nano": float(slope),
        "residual_std_s": float(resid.std()),
        "residual_p95_abs_s": float(np.quantile(np.abs(resid), 0.95)),
        "nano_monotonic_fraction": float(np.mean(np.diff(nano) > 0)),
    })
    if pulses:
        pn = np.asarray([row["nano_ms"] for row in pulses if isinstance(row["nano_ms"], (int, float))], dtype=np.float64)
        report["loaded_nano_inside_event_range"] = float(np.mean((pn >= nano.min()) & (pn <= nano.max()))) if len(pn) else None
        report["loaded_utc_present"] = int(sum(isinstance(row["utc"], str) for row in pulses))
    # A slope near 0.001 means the counter is milliseconds. Residual under 2s would be usable.
    usable = abs(slope - 0.001) < 0.0002 and report["residual_p95_abs_s"] < 2.0
    report["status"] = "ALIGNED" if usable else "NOT_RELIABLE"
    report["operational_load_features"] = "excluded"
    report["reason"] = (
        "Load pulses have no UTC timestamp. A nano_ms map can be estimated from fault events, "
        "but train episodes without ESR have no pulses, so pulse presence would expose the ESR protocol."
    )
    return report


def protocol_audit(episodes):
    rows = []
    for episode in episodes.values():
        if episode["split"] == "test":
            continue
        active = int(np.sum(np.asarray(episode["stage"]) == "active"))
        rows.append((episode["split"], episode["y"], active))
    train = [row for row in rows if row[0] == "train"]
    val = [row for row in rows if row[0] == "val"]
    model = HistGradientBoostingClassifier(max_iter=50, random_state=SEED)
    model.fit(np.asarray([[row[2]] for row in train]), [row[1] for row in train])
    pred = model.predict(np.asarray([[row[2]] for row in val]))
    return {
        "feature": "active sample count",
        "val_macro_f1": float(f1_score([row[1] for row in val], pred, labels=list(EIGHT), average="macro", zero_division=0)),
        "used_as_model_input": False,
    }


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    episodes, extra = stream_episodes(args.data)
    audit = extra["audit"]
    print("sha", audit["sha256"], "episodes", audit["episodes"], flush=True)
    if audit["sha256"] != "bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073":
        raise SystemExit("dataset sha does not match V1")
    audit["protocol_length"] = protocol_audit(episodes)
    audit["alignment"] = alignment_report(extra["nano_pairs"], extra["pulses"])
    print("protocol", round(audit["protocol_length"]["val_macro_f1"], 4), "alignment", audit["alignment"]["status"], flush=True)
    length_rows = []
    chosen_window = None
    best_length = -1.0
    for window in (10, 20, 30, 60):
        packed = collect(episodes, window)
        x_train, y_train = stack(packed, "train", 12, None)
        scaler = StandardScaler().fit(x_train)
        model = fit_logistic(scaler.transform(x_train), y_train)
        score, _ = score_split(packed, "val", model, scaler, EIGHT, persistence=3)
        length_rows.append({"window_s": window, "model": "logistic", "persistence": 3, "val": score})
        print("window", window, round(score["macro_f1"], 4), "fa", score["none_false_alarms"], flush=True)
        if score["macro_f1"] > best_length:
            best_length = score["macro_f1"]
            chosen_window = window
            kept = packed
            kept_scaler_train = (x_train, y_train)
    print("chosen window", chosen_window, flush=True)
    packed = kept
    x_train, y_train = kept_scaler_train
    scaler = StandardScaler().fit(x_train)
    x_train_s = scaler.transform(x_train)
    results = []
    fitted = {}
    model = fit_logistic(x_train_s, y_train)
    score, _ = score_split(packed, "val", model, scaler, EIGHT, 3)
    results.append({"name": "logistic", "status": "COMPLETED", "val": score})
    fitted["logistic"] = model
    print("logistic", round(score["macro_f1"], 4), flush=True)
    for name in ("extra_trees", "hist_gradient_boosting", "lightgbm"):
        model = fit_trees(name, x_train_s, y_train)
        score, _ = score_split(packed, "val", model, scaler, EIGHT, 3)
        results.append({"name": name, "status": "COMPLETED", "val": score})
        fitted[name] = model
        print(name, round(score["macro_f1"], 4), "fa", score["none_false_alarms"], flush=True)
    x_val, y_val = stack(packed, "val", 12, None)
    net, curve, labels = fit_torch(x_train_s, y_train, scaler.transform(x_val), y_val, EIGHT, subset(packed, EIGHT), scaler)
    head = TorchHead(net, EIGHT)
    score, _ = score_split(packed, "val", head, scaler, EIGHT, 3)
    results.append({"name": "torch_mlp", "status": "COMPLETED", "val": score, "epochs": curve})
    fitted["torch_mlp"] = head
    print("torch_mlp", round(score["macro_f1"], 4), "epochs", len(curve), flush=True)
    seeds = []
    for seed in (0, 1, 2):
        model = fit_trees("extra_trees", x_train_s, y_train, seed=seed)
        seed_score, _ = score_split(packed, "val", model, scaler, EIGHT, 3)
        seeds.append(seed_score["macro_f1"])
    print("extra_trees seeds", [round(value, 4) for value in seeds], flush=True)

    def rank(row):
        return (row["val"]["macro_f1"], -row["val"]["none_false_alarms"])

    winner = max(results, key=rank)
    # Single-fault models on the same windows, single-fault episodes only.
    single_packed = subset(packed, SINGLE)
    xs, ys = stack(single_packed, "train", 12, SINGLE)
    single_scaler = StandardScaler().fit(xs)
    xs = single_scaler.transform(xs)
    single_results = []
    single_fitted = {}
    for name in ("logistic", "extra_trees", "hist_gradient_boosting", "lightgbm"):
        model = fit_logistic(xs, ys) if name == "logistic" else fit_trees(name, xs, ys)
        score, _ = score_split(single_packed, "val", model, single_scaler, SINGLE, 3)
        single_results.append({"name": name, "status": "COMPLETED", "val": score})
        single_fitted[name] = model
        print("A", name, round(score["macro_f1"], 4), "fa", score["none_false_alarms"], flush=True)
    single_winner = max(single_results, key=rank)
    # Test once.
    b_score, b_rows = score_split(packed, "test", fitted[winner["name"]], scaler, EIGHT, 3)
    a_score, a_rows = score_split(single_packed, "test", single_fitted[single_winner["name"]], single_scaler, SINGLE, 3)
    # Same B winner on the single-fault test episodes.
    _ids, truth_s, pred_s = episode_calls(
        {eid: item for eid, item in single_packed.items() if item["split"] == "test"},
        fitted[winner["name"]], scaler, EIGHT, 3,
    )
    b_on_single = metrics(truth_s, pred_s, SINGLE)
    # Persistence ablation on the chosen B model, validation only.
    persistence_rows = []
    for persistence in (1, 3, 5):
        score, _ = score_split(packed, "val", fitted[winner["name"]], scaler, EIGHT, persistence)
        persistence_rows.append({"persistence": persistence, "val_macro_f1": score["macro_f1"], "val_none_false_alarms": score["none_false_alarms"]})
    out = ROOT / "results"
    write_json(out / "summary.json", {
        "dataset": audit,
        "window_comparison_val": length_rows,
        "chosen_window_s": chosen_window,
        "experiment_b_val": [{k: v for k, v in row.items() if k != "epochs"} | {"epochs_ran": len(row.get("epochs") or [])} for row in results],
        "experiment_b_winner": winner["name"],
        "experiment_b_test": b_score,
        "experiment_a_val": single_results,
        "experiment_a_winner": single_winner["name"],
        "experiment_a_test": a_score,
        "b_winner_on_single_test": {k: v for k, v in b_on_single.items() if k != "confusion"},
        "extra_trees_val_seeds": seeds,
        "persistence_val": persistence_rows,
        "reproduction": "PARTIAL_REPRODUCTION",
        "reproduction_missing": [
            "saved softmax and multilabel weights",
            "residual coef and residual_std",
            "load ESR threshold and coefficients",
            "z_mean z_std z_min z_max because they require the residual model",
        ],
    })
    write_json(out / "torch_curve.json", curve)
    def dump_predictions(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write("episode_id,truth,prediction\n")
            for eid, y_true, y_pred in rows:
                handle.write(f"{eid},{y_true},{y_pred}\n")
    dump_predictions(out / "experiment_b_predictions.csv", b_rows)
    dump_predictions(out / "experiment_a_predictions.csv", a_rows)
    print("A", single_winner["name"], round(a_score["macro_f1"], 4), a_score["accuracy"], a_score["none_false_alarms"], flush=True)
    print("B", winner["name"], round(b_score["macro_f1"], 4), b_score["accuracy"], b_score["none_false_alarms"], flush=True)


if __name__ == "__main__":
    main()
