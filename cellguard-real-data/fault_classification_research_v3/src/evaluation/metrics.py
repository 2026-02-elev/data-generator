"""Episode metrics. Window rows are never treated as independent test samples."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)

FAULTS = ("ESR", "HEAT", "LEAK")


def bits_from_class(name: str) -> tuple[int, int, int]:
    parts = set() if name == "NONE" else set(str(name).split("+"))
    return tuple(int(fault in parts) for fault in FAULTS)


def class_from_bits(bits) -> str:
    active = [fault for fault, bit in zip(FAULTS, bits) if int(bit)]
    return "NONE" if not active else "+".join(active)


def summarize(truth, pred, labels) -> dict:
    truth = np.asarray(truth)
    pred = np.asarray(pred)
    per = {}
    for label in labels:
        support = int(np.sum(truth == label))
        correct = int(np.sum((truth == label) & (pred == label)))
        fp = int(np.sum((truth != label) & (pred == label)))
        per[label] = {
            "support": support,
            "correct": correct,
            "recall": float(correct / support) if support else None,
            "precision": float(correct / (correct + fp)) if correct + fp else None,
        }
    yt = np.vstack([bits_from_class(name) for name in truth]) if len(truth) else np.zeros((0, 3))
    yp = np.vstack([bits_from_class(name) for name in pred]) if len(pred) else np.zeros((0, 3))
    label_metrics = {}
    for index, fault in enumerate(FAULTS):
        if len(yt) == 0:
            label_metrics[fault] = {"support": 0, "recall": None, "precision": None, "f1": None}
            continue
        support = int(yt[:, index].sum())
        tp = int(((yt[:, index] == 1) & (yp[:, index] == 1)).sum())
        fp = int(((yt[:, index] == 0) & (yp[:, index] == 1)).sum())
        precision = float(tp / (tp + fp)) if tp + fp else None
        recall = float(tp / support) if support else None
        f1 = None if precision is None or recall is None or precision + recall == 0 else 2 * precision * recall / (precision + recall)
        label_metrics[fault] = {"support": support, "tp": tp, "fp": fp, "precision": precision, "recall": recall, "f1": f1}
    none_support = int(np.sum(truth == "NONE"))
    none_fp = int(np.sum((truth == "NONE") & (pred != "NONE")))
    return {
        "n": int(len(truth)),
        "accuracy": float(accuracy_score(truth, pred)) if len(truth) else None,
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)) if len(truth) else None,
        "macro_precision": float(precision_score(truth, pred, labels=list(labels), average="macro", zero_division=0)) if len(truth) else None,
        "macro_recall": float(recall_score(truth, pred, labels=list(labels), average="macro", zero_division=0)) if len(truth) else None,
        "macro_f1": float(f1_score(truth, pred, labels=list(labels), average="macro", zero_division=0)) if len(truth) else None,
        "weighted_f1": float(f1_score(truth, pred, labels=list(labels), average="weighted", zero_division=0)) if len(truth) else None,
        "none_false_alarms": none_fp,
        "none_support": none_support,
        "none_false_alarm_rate": float(none_fp / none_support) if none_support else None,
        "label_macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)) if len(truth) else None,
        "label_micro_f1": float(f1_score(yt, yp, average="micro", zero_division=0)) if len(truth) else None,
        "label_sample_f1": float(f1_score(yt, yp, average="samples", zero_division=0)) if len(truth) else None,
        "hamming_loss": float(hamming_loss(yt, yp)) if len(truth) else None,
        "jaccard_samples": float(jaccard_score(yt, yp, average="samples", zero_division=0)) if len(truth) else None,
        "bit_false_positives": int(((yp == 1) & (yt == 0)).sum()) if len(truth) else 0,
        "bit_false_negatives": int(((yp == 0) & (yt == 1)).sum()) if len(truth) else 0,
        "count_accuracy": float(np.mean(yt.sum(axis=1) == yp.sum(axis=1))) if len(truth) else None,
        "per_class": per,
        "label_metrics": label_metrics,
        "confusion": confusion_matrix(truth, pred, labels=list(labels)).tolist() if len(truth) else [],
    }
