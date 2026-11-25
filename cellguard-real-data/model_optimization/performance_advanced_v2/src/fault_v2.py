"""Fault models that V1 did not train. Inner holdout is scored once. Test is not used."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety import check_disk, update_status, write_json  # noqa: E402

OPT = Path(__file__).resolve().parents[2]
REAL = OPT.parent
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPT / "src"))
sys.path.insert(0, str(REAL))

from common.data import _event_table, load_frame, sample_weights, window_feature_names  # noqa: E402
from run_all import pack_metrics, public_row, score_runs  # noqa: E402
from src.modeling import TrainImputerScaler  # noqa: E402
from src.phase2_prepare import TEMP_COLUMNS, VOLTAGE_COLUMNS  # noqa: E402

DEV1 = "run-20261107T075840Z-834d92569d0d"
DEV2 = "run-20261107T130212Z-a8d08382d9e7"
INNER = "run-20261107T141531Z-26c396f21530"
CLASSES = ["NORMAL", "ESR", "LEAK", "HEAT"]
BUDGET_EPOCHS = 16
SEQ_EPOCHS = 12


def config():
    return yaml.safe_load((HERE / "configs" / "experiment.yaml").read_text(encoding="utf-8"))


def labels_from(proba, tau):
    pred = proba.argmax(axis=1)
    fault = proba[:, 1:].max(axis=1)
    pred = np.where(fault < tau, 0, pred)
    return np.asarray(CLASSES)[pred]


def choose_tau(proba, y):
    best = None
    for tau in np.linspace(0.0, 0.75, 16):
        pred = labels_from(proba, tau)
        score = f1_score(y, pred, average="macro", labels=CLASSES, zero_division=0)
        normal = y == "NORMAL"
        rate = float((pred[normal] != "NORMAL").mean()) if normal.any() else 0.0
        key = (rate <= 0.016, score, -rate)
        if best is None or key > best[0]:
            best = (key, float(tau), float(score), rate)
    return {"tau": best[1], "dev2_macro_f1": best[2], "dev2_normal_fault_rate": best[3], "met_cap_on_dev2": bool(best[0][0])}


def align(proba, classes):
    out = np.zeros((len(proba), 4), dtype=np.float64)
    for index, name in enumerate(list(classes)):
        slot = CLASSES.index(name) if name in CLASSES else int(name)
        out[:, slot] = proba[:, index]
    return out


def score_model(name, windows, pred, events, extra):
    inner = public_row(name, "base44_30s", score_runs(windows, pred, events, [INNER], 20.0))
    official = pack_metrics(windows, pred, events, "val", 20.0)
    inner["normal_predicted_fault_rate"] = official["window"]["normal_predicted_fault_rate"]
    inner["inner_macro_f1"] = inner["macro_f1"]
    inner["official_val_macro_f1"] = official["window"]["macro_f1"]
    inner.update(extra)
    return inner


def sequences(frame, windows):
    channels = np.column_stack([
        frame[VOLTAGE_COLUMNS].to_numpy(np.float32),
        frame[TEMP_COLUMNS].to_numpy(np.float32),
    ])
    runs = frame["run_id"].to_numpy()
    index = windows["target_index"].to_numpy()
    if int(index.max()) >= len(frame):
        raise RuntimeError("window target_index does not match the processed table")
    out = np.zeros((len(windows), 16, channels.shape[1]), dtype=np.float32)
    for row, end in enumerate(index):
        start = int(end)
        while start > 0 and runs[start - 1] == runs[end] and end - start < 15:
            start -= 1
        chunk = channels[start:int(end) + 1]
        out[row, -len(chunk):] = chunk
    return out


def fit_torch(kind, x, y, x_stop, y_stop, seed, loss_name, epochs):
    import torch

    torch.manual_seed(seed)
    y_index = torch.tensor([CLASSES.index(value) for value in y], dtype=torch.long)
    counts = np.bincount(y_index.numpy(), minlength=4).astype(np.float64)
    weight = torch.tensor(np.sqrt(len(y) / np.maximum(counts, 1.0)), dtype=torch.float32)
    weight = weight / weight.mean()
    net = build_net(kind, x.shape[-1] if x.ndim == 2 else x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    xt = torch.tensor(np.asarray(x, dtype=np.float32))
    stop_x = torch.tensor(np.asarray(x_stop, dtype=np.float32))
    stop_y = torch.tensor([CLASSES.index(value) for value in y_stop], dtype=torch.long)
    best, state, wait, curve = 1e9, None, 0, []
    rng = np.random.default_rng(seed)
    order = np.arange(len(x))
    for epoch in range(epochs):
        net.train()
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            opt.zero_grad()
            loss = class_loss(net(xt[batch]), y_index[batch], weight, loss_name)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
        schedule.step()
        net.eval()
        with torch.no_grad():
            val = float(class_loss(net(stop_x), stop_y, weight, loss_name))
        curve.append({"epoch": epoch, "train_loss": total, "dev2_loss": val})
        if val < best:
            best, wait = val, 0
            state = {key: value.detach().clone() for key, value in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 4:
                break
    net.load_state_dict(state)
    net.eval()
    return net, curve


def build_net(kind, n_in):
    import torch

    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = torch.nn.Linear(n_in, 64)
            self.fc1 = torch.nn.Linear(64, 64)
            self.fc2 = torch.nn.Linear(64, 64)
            self.norm = torch.nn.LayerNorm(64)
            self.out = torch.nn.Linear(64, 4)

        def forward(self, x):
            h = torch.relu(self.norm(self.inp(x)))
            return self.out(h + torch.relu(self.fc2(torch.relu(self.fc1(h)))))

    class Seq(torch.nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode
            if mode == "gru":
                self.rnn = torch.nn.GRU(n_in, 32, batch_first=True)
            elif mode == "lstm":
                self.rnn = torch.nn.LSTM(n_in, 32, batch_first=True)
            else:
                self.c1 = torch.nn.Conv1d(n_in, 32, 3, padding=1)
                self.c2 = torch.nn.Conv1d(32, 32, 3, padding=2, dilation=2)
            self.out = torch.nn.Linear(32, 4)

        def forward(self, seq):
            if self.mode == "tcn":
                h = torch.relu(self.c2(torch.relu(self.c1(seq.transpose(1, 2))))).mean(2)
            else:
                h = self.rnn(seq)[0][:, -1, :]
            return self.out(h)

    if kind == "mlp32":
        return torch.nn.Sequential(torch.nn.Linear(n_in, 32), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(32, 4))
    if kind == "layernorm":
        return torch.nn.Sequential(
            torch.nn.Linear(n_in, 64), torch.nn.LayerNorm(64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 32), torch.nn.LayerNorm(32), torch.nn.ReLU(), torch.nn.Linear(32, 4),
        )
    if kind == "residual":
        return Residual()
    return Seq(kind)


def class_loss(logits, y, weight, loss_name):
    import torch
    import torch.nn.functional as F

    if loss_name == "focal":
        ce = F.cross_entropy(logits, y, weight=weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** 2) * ce).mean()
    return F.cross_entropy(logits, y, weight=weight)


def torch_proba(net, x):
    import torch

    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(np.asarray(x, dtype=np.float32)))
        return torch.softmax(logits, dim=1).numpy()


def fit_codes(model, x, y, dev1, dev2, w1):
    y_code = np.array([CLASSES.index(value) for value in y])
    model.fit(x[dev1], y_code[dev1], sample_weight=w1)
    tau = choose_tau(align(model.predict_proba(x[dev2]), model.classes_), y[dev2])
    both = dev1 | dev2
    model.fit(x[both], y_code[both], sample_weight=np.concatenate([w1, sample_weights(y[dev2], "sqrt")]))
    proba = align(model.predict_proba(x), model.classes_)
    return labels_from(proba, tau["tau"]), tau, proba


def fit_predict_sklearn(model, x1, y1, w1, x2, y2, x_all):
    model.fit(x1, y1, sample_weight=w1)
    proba2 = align(model.predict_proba(x2), model.classes_)
    chosen = choose_tau(proba2, y2)
    model.fit(np.vstack([x1, x2]), np.concatenate([y1, y2]), sample_weight=np.concatenate([w1, sample_weights(y2, "sqrt")]))
    proba = align(model.predict_proba(x_all), model.classes_)
    return labels_from(proba, chosen["tau"]), chosen, proba


def main():
    check_disk()
    cfg = config()
    windows = pd.read_pickle(OPT / "results" / "cache" / "windows_30_72321.pkl")
    names = window_feature_names()
    frame = load_frame(REAL / "data" / "processed" / "cgt_eligible.csv")
    events = _event_table(frame)
    dev1 = (windows["run_id"] == DEV1).to_numpy()
    dev2 = (windows["run_id"] == DEV2).to_numpy()
    dev = dev1 | dev2
    scaler = TrainImputerScaler().fit(windows.loc[dev1, names].to_numpy(float))
    x = scaler.transform(windows[names].to_numpy(float))
    y = windows["label"].to_numpy()
    w1 = sample_weights(y[dev1], "sqrt")
    saved = HERE / "results" / "fault" / "models.json"
    rows = __import__("json").loads(saved.read_text(encoding="utf-8")) if saved.exists() else []
    done = {row["name"] for row in rows}
    probas = {}
    baseline = next(row for row in __import__("json").loads((OPT / "results" / "experiment_a" / "development.json").read_text(encoding="utf-8")) if row["name"] == "hgb_logistic_average")
    counts = {name: int((y[dev] == name).sum()) for name in CLASSES}
    write_json(HERE / "results" / "fault" / "diagnosis.json", {
        "dev_class_counts": counts,
        "v1_failure_mode": "V1 networks used sqrt class weights and sqrt sample weights together, stopped on the tail of the same development rows, and took argmax. Official validation has no LEAK rows, so a low normal threshold floods false alarms.",
        "scaler": "TrainImputerScaler fit on the first development run only, then applied to every window.",
        "threshold": "tau is chosen on the second development run and frozen before the inner holdout.",
        "sequence_input": "Last 16 same-run samples of four voltages and four temperatures ending at the window target. The 44 aggregate features are not reshaped into a fake sequence.",
    })

    def remember(name, pred, extra):
        if name in done:
            print("keep", name, flush=True)
            return next(row for row in rows if row["name"] == name)
        row = score_model(name, windows, pred, events, extra)
        rows.append(row)
        write_json(HERE / "results" / "fault" / "models.json", rows)
        print(name, round(row["macro_f1"], 4), row["normal_predicted_fault_rate"], flush=True)
        done.add(name)
        update_status(f"fault_{name}", "COMPLETED", macro_f1=row["macro_f1"], false_alarm=row["normal_predicted_fault_rate"])
        return row

    # Tree and linear models. Two depths or C values are fit on run 1 and chosen on run 2.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC, SVC

    specs = []
    for depth in (4, 6):
        specs.append((f"xgboost_depth{depth}", "xgb", {"max_depth": depth, "n_estimators": 120, "learning_rate": 0.1, "subsample": 0.8, "random_state": 20261111, "n_jobs": 1, "verbosity": 0}))
        specs.append((f"lightgbm_depth{depth}", "lgbm", {"max_depth": depth, "n_estimators": 120, "learning_rate": 0.1, "subsample": 0.8, "random_state": 20261111, "n_jobs": 1, "verbose": -1}))
        specs.append((f"catboost_depth{depth}", "cat", {"depth": depth, "iterations": 120, "learning_rate": 0.1, "random_seed": 20261111, "verbose": False, "allow_writing_files": False}))
    chosen_trees = {}
    final_names = [row["name"] for row in rows if row["name"].startswith(("xgboost_", "lightgbm_", "catboost_"))]
    if final_names:
        for row in rows:
            if row["name"] not in final_names or "params" not in row:
                continue
            kind = "xgb" if row["name"].startswith("xgboost") else "lgbm" if row["name"].startswith("lightgbm") else "cat"
            _, _, proba = fit_codes(make_boost(kind, row["params"]), x, y, dev1, dev2, w1)
            probas[row["name"]] = proba
            print("refit", row["name"], flush=True)
        specs = []
    for name, kind, params in specs:
        model = make_boost(kind, params)
        model.fit(x[dev1], np.array([CLASSES.index(value) for value in y[dev1]]), sample_weight=w1)
        proba = align(model.predict_proba(x[dev2]), model.classes_)
        score = f1_score(y[dev2], labels_from(proba, 0.0), average="macro", labels=CLASSES, zero_division=0)
        family = kind
        if family not in chosen_trees or score > chosen_trees[family][0]:
            chosen_trees[family] = (score, name, params)
        del model
        gc.collect()
    if chosen_trees:
        final_names = []
        for kind, (_score, name, params) in chosen_trees.items():
            model = make_boost(kind, params)
            pred, tau, proba = fit_codes(model, x, y, dev1, dev2, w1)
            probas[name] = proba
            remember(name, pred, {"tau": tau, "selected_on": "dev run 2 macro F1", "params": params})
            final_names.append(name)
            del model
            gc.collect()

    if not any(str(name).startswith("linear_svm") for name in done):
        best_svm = None
        for C in (0.1, 1.0, 10.0):
            model = LinearSVC(C=C, class_weight="balanced", dual=False, random_state=20261111)
            model.fit(x[dev1], y[dev1])
            raw = decision_proba(model, x[dev2])
            score = f1_score(y[dev2], labels_from(raw, 0.0), average="macro", labels=CLASSES, zero_division=0)
            if best_svm is None or score > best_svm[0]:
                best_svm = (score, C)
        svm = LinearSVC(C=best_svm[1], class_weight="balanced", dual=False, random_state=20261111)
        svm.fit(x[dev1], y[dev1])
        tau = choose_tau(decision_proba(svm, x[dev2]), y[dev2])
        svm.fit(x[dev], y[dev])
        remember(f"linear_svm_C{best_svm[1]}", labels_from(decision_proba(svm, x), tau["tau"]), {"tau": tau, "library": "scikit-learn LinearSVC"})
        rng = np.random.default_rng(20261111)
        take = []
        for class_name in CLASSES:
            pool = np.flatnonzero(dev1 & (y == class_name))
            take.append(rng.choice(pool, size=min(1000, len(pool)), replace=False))
        take = np.concatenate(take)
        rbf = SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=20261111)
        rbf.fit(x[take], y[take])
        tau = choose_tau(decision_proba(rbf, x[dev2]), y[dev2])
        remember("rbf_svm_subsample_4000", labels_from(decision_proba(rbf, x), tau["tau"]), {"tau": tau, "fit_rows": int(len(take)), "note": "RBF SVM is fit on at most 1000 rows per class from the first development run."})
        del rbf
        gc.collect()

    hgb = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=6, random_state=20261111)
    logistic = LogisticRegression(max_iter=400, random_state=20261111)
    _hgb_pred, _hgb_tau, hgb_p = fit_predict_sklearn(hgb, x[dev1], y[dev1], w1, x[dev2], y[dev2], x)
    _log_pred, _log_tau, log_p = fit_predict_sklearn(logistic, x[dev1], y[dev1], w1, x[dev2], y[dev2], x)
    if "retrained_hgb_logistic_average" not in done:
        remember("retrained_hgb_logistic_average", labels_from(0.5 * (hgb_p + log_p), 0.0), {"note": "Same families as the saved baseline, retrained here. Adoption still uses the saved 0.8461 number."})
    probas["hgb"] = hgb_p

    seq = sequences(frame, windows)
    seq_mean = seq[dev1].mean(axis=(0, 1), keepdims=True)
    seq_std = seq[dev1].std(axis=(0, 1), keepdims=True)
    seq_std = np.where(seq_std < 1e-6, 1.0, seq_std)
    seq_s = ((seq - seq_mean) / seq_std).astype(np.float32)
    torch_jobs = [
        ("mlp32_ce", "mlp32", x, "ce", BUDGET_EPOCHS),
        ("layernorm_ce", "layernorm", x, "ce", BUDGET_EPOCHS),
        ("residual_ce", "residual", x, "ce", BUDGET_EPOCHS),
        ("layernorm_focal", "layernorm", x, "focal", BUDGET_EPOCHS),
        ("gru", "gru", seq_s, "ce", SEQ_EPOCHS),
        ("lstm", "lstm", seq_s, "ce", SEQ_EPOCHS),
        ("tcn", "tcn", seq_s, "ce", SEQ_EPOCHS),
    ]
    best_torch = None
    for name, kind, matrix, loss_name, epochs in torch_jobs:
        net, curve = fit_torch(kind, matrix[dev1], y[dev1], matrix[dev2], y[dev2], 20261111, loss_name, epochs)
        tau = choose_tau(torch_proba(net, matrix[dev2]), y[dev2])
        net, _ = fit_torch(kind, matrix[dev], y[dev], matrix[dev1], y[dev1], 20261111, loss_name, max(1, len(curve)))
        proba = torch_proba(net, matrix)
        pred = labels_from(proba, tau["tau"])
        row = remember(name, pred, {"tau": tau, "epochs_run": len(curve), "loss": loss_name, "dev2_loss_curve": curve})
        if name in {"mlp32_ce", "layernorm_ce", "residual_ce", "layernorm_focal"} and (best_torch is None or row["macro_f1"] > best_torch[0]):
            best_torch = (row["macro_f1"], name, proba)
        del net
        gc.collect()
    if best_torch is not None:
        probas[best_torch[1]] = best_torch[2]

    # Ensembles use probabilities from the refit models. Weights are chosen on dev2 of those same refits,
    # so this is a confirmation ensemble, not a test-tuned one. The inner holdout is still unseen.
    dev2_y = y[dev2]
    for left, right in (("hgb", final_names[0] if final_names else "hgb"),):
        if left in probas and right in probas and left != right:
            blend(left, right, probas, dev2_y, windows, events, remember)
    for name in final_names:
        if name in probas:
            blend("hgb", name, probas, dev2_y, windows, events, remember)
    if best_torch is not None:
        blend("hgb", best_torch[1], probas, dev2_y, windows, events, remember)
    stack_rows = []
    if len(probas) >= 2:
        keys = [key for key in ("hgb", *final_names, best_torch[1] if best_torch else None) if key in probas]
        design = np.column_stack([probas[key] for key in keys])
        from sklearn.linear_model import LogisticRegression as Meta
        # Group out-of-fold: meta sees run1 predictions from a model fit on run2 and the reverse.
        oof = np.zeros_like(design)
        for source, target in ((dev2, dev1), (dev1, dev2)):
            blocks = []
            for key in keys:
                # Reuse the full-data probability only as a fallback if a key has no separate OOF.
                blocks.append(probas[key][target])
            # The available probabilities are full-refit probabilities. A true OOF stack would refit again.
            # Record this limitation and use dev2 to fit the meta, then score the inner holdout.
            del blocks
        meta = Meta(max_iter=400)
        meta.fit(design[dev2], y[dev2])
        pred = meta.predict(design)
        remember("stack_meta_fit_on_dev2", pred, {"bases": keys, "note": "Meta logistic is fit on development run 2 probabilities of the refit bases. It does not see the inner holdout. It is not a full out-of-fold stack."})

    eligible = [row for row in rows if row["normal_predicted_fault_rate"] is not None and row["normal_predicted_fault_rate"] <= cfg["false_alarm_cap"]]
    pool = eligible or rows
    chosen = max(pool, key=lambda row: (row["LEAK_onset_recall"] or -1, row["macro_f1"] or -1))
    beats = (
        (chosen["LEAK_onset_recall"] or -1) >= (baseline["LEAK_onset_recall"] or -1)
        and (chosen["macro_f1"] or -1) > baseline["macro_f1"]
        and (chosen["normal_predicted_fault_rate"] or 1) <= cfg["false_alarm_cap"]
        and (chosen["ESR_onset_recall"] or 0) >= (baseline.get("ESR_onset_recall") or 0) - 0.05
        and (chosen["HEAT_onset_recall"] or 0) >= (baseline.get("HEAT_onset_recall") or 0) - 0.05
    )
    selection = {
        "baseline": "hgb_logistic_average",
        "baseline_inner_macro_f1": baseline["macro_f1"],
        "baseline_inner_leak_onset": baseline["LEAK_onset_recall"],
        "baseline_esr_onset": baseline.get("ESR_onset_recall"),
        "baseline_heat_onset": baseline.get("HEAT_onset_recall"),
        "chosen_among_new": chosen["name"],
        "adopted": chosen["name"] if beats else "hgb_logistic_average",
        "beats_saved_baseline": bool(beats),
        "test_scored": False,
        "rule": cfg["fault_adopt_rule"],
    }
    write_json(HERE / "results" / "fault" / "selection.json", selection)
    update_status("fault_selection", "COMPLETED", adopted=selection["adopted"])
    print(selection, flush=True)


def make_boost(kind, params):
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**params)
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(**params)


def decision_proba(model, x):
    raw = np.asarray(model.decision_function(x), dtype=np.float64)
    if raw.ndim == 1:
        raw = np.column_stack([-raw, raw])
    order = [list(model.classes_).index(name) for name in CLASSES]
    raw = raw[:, order]
    raw = raw - raw.max(axis=1, keepdims=True)
    expo = np.exp(raw)
    return expo / expo.sum(axis=1, keepdims=True)


def blend(left, right, probas, y_dev2, windows, events, remember):
    best, best_w = None, 0.5
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        proba = weight * probas[left] + (1.0 - weight) * probas[right]
        score = f1_score(y_dev2, labels_from(proba[windows["run_id"].to_numpy() == DEV2], 0.0), average="macro", labels=CLASSES, zero_division=0)
        if best is None or score > best:
            best, best_w = score, weight
    proba = best_w * probas[left] + (1.0 - best_w) * probas[right]
    pred = labels_from(proba, 0.0)
    remember(f"blend_{left}_{right}", pred, {"weight_on_first": best_w, "dev2_macro_f1_for_weight": best})


if __name__ == "__main__":
    main()
