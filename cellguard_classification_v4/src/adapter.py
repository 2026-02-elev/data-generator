"""Classifier-only adapter.

The residual scorer, load-ESR check, persistence rules, and episode scorer stay
in the pinned teammate package. This module replaces the MLP forward pass.
"""

from collections import deque

import numpy as np

FEATURES = [
    "z_mean", "z_std", "z_min", "z_max",
    "rest_slope_mv_s", "has_rest",
    "load_offset_mv", "has_load",
    "max_jump_mv",
    "temp_dev_c", "temp_valid", "temp_rise_c",
    "frac_charge", "frac_discharge",
    "v_mean",
    "abs_current_a", "current_valid",
]
FAULT_BITS = ("esr", "leak", "heat")
SINGLE_CLASSES = ("normal", "esr", "leak", "heat")
PRIORITY = ("esr", "leak", "heat")


def align_proba(model, features, n_classes):
    raw = model.predict_proba(features)
    out = np.zeros((len(features), n_classes), dtype=float)
    for column, label in enumerate(model.classes_):
        out[:, int(label)] = raw[:, column]
    return out


def positive_proba(model, features):
    raw = model.predict_proba(features)
    classes = [int(c) for c in model.classes_]
    if 1 not in classes:
        return np.zeros(len(features), dtype=float)
    return raw[:, classes.index(1)]


def representative(detected, row):
    if not detected:
        return "normal"
    if len(detected) == 1:
        return detected[0]
    rank = {name: i for i, name in enumerate(PRIORITY)}

    def key(name):
        return (-float(row[FAULT_BITS.index(name)]), rank[name])

    return min(detected, key=key)


def decode_single(probs):
    probs = np.asarray(probs, dtype=float)
    label = [SINGLE_CLASSES[int(j)] for j in probs.argmax(axis=1)]
    labels = [[] if name == "normal" else [name] for name in label]
    return {
        "probs": probs,
        "label": label,
        "labels": labels,
        "classifier_type": "single_label",
        "probs_layout": "softmax_classes",
        "is_multi_fault": [len(row) >= 2 for row in labels],
    }


def decode_multi(probs, thresholds):
    probs = np.asarray(probs, dtype=float)
    labels, label = [], []
    for row in probs:
        detected = [name for name in FAULT_BITS if float(row[FAULT_BITS.index(name)]) >= float(thresholds[name])]
        labels.append(detected)
        label.append(representative(detected, row))
    return {
        "probs": probs,
        "fault_probs": probs,
        "label": label,
        "labels": labels,
        "classifier_type": "multilabel",
        "probs_layout": "independent_faults",
        "is_multi_fault": [len(row) >= 2 for row in labels],
        "thresholds": {name: float(thresholds[name]) for name in FAULT_BITS},
    }


class SwapClassifier:
    """Same window and residual buffer as FaultClassifier.update at the pinned commit."""

    def __init__(self, residual_model, predict, kind, thresholds=None, window_s=20, min_valid=0.5):
        from app.edge_ref.residual import ResidualScorer

        if kind not in ("single_label", "multilabel"):
            raise ValueError(kind)
        self.residual = ResidualScorer(residual_model)
        self.predict = predict
        self.classifier_type = kind
        self.thresholds = thresholds or {name: 0.5 for name in FAULT_BITS}
        self.window = int(window_s)
        self.min_valid = float(min_valid)
        self.buf = deque(maxlen=self.window)

    def update(self, step):
        residual = self.residual.update(step)
        regime = 1 if step["charge"] else 2 if step["discharge"] else 0
        current = np.nan
        self.buf.append((
            float(step["t"]),
            np.asarray(step["v"], dtype=float),
            residual["z"] if residual["valid"] else np.full(4, np.nan),
            regime,
            np.asarray(step.get("temp", [np.nan] * 4), dtype=float),
            current,
        ))
        if len(self.buf) < self.window:
            return None
        columns = [np.array([row[i] for row in self.buf]) for i in range(6)]
        t, v, z, regime_a, temp, current_a = columns
        valid = np.isfinite(z).all(axis=1)
        if valid.mean() < self.min_valid:
            return None
        from app.edge_ref.classifier import window_features

        finite_z = np.where(np.isfinite(z), z, 0.0)
        feats = window_features(t, v, finite_z, regime_a, temp, current_a)
        if feats.shape != (4, len(FEATURES)):
            raise RuntimeError(f"feature shape {feats.shape}")
        probs = np.asarray(self.predict(feats), dtype=float)
        if self.classifier_type == "single_label":
            return decode_single(probs)
        return decode_multi(probs, self.thresholds)
