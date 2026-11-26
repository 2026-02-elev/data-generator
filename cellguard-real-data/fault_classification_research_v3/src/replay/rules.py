"""Causal episode decisions. Each rule uses only the current and previous windows."""
from __future__ import annotations

from collections import Counter

import numpy as np

from evaluation.metrics import FAULTS, class_from_bits


def sticky_last(calls, persistence: int) -> str:
    chosen = "NONE"
    run = 0
    previous = None
    for call in calls:
        run = run + 1 if call == previous else 1
        previous = call
        if run >= persistence and call != "NONE":
            chosen = str(call)
    return chosen


def first_stable(calls, persistence: int) -> str:
    run = 0
    previous = None
    for call in calls:
        run = run + 1 if call == previous else 1
        previous = call
        if run >= persistence and call != "NONE":
            return str(call)
    return "NONE"


def k_of_n(calls, k: int, n: int) -> str:
    chosen = "NONE"
    labels = list(calls)
    for index in range(len(labels)):
        window = labels[max(0, index - n + 1):index + 1]
        if len(window) < n:
            continue
        counts = Counter(label for label in window if label != "NONE")
        if not counts:
            continue
        label, count = counts.most_common(1)[0]
        if count >= k:
            chosen = label
    return chosen


def majority(calls) -> str:
    counts = Counter(calls)
    return counts.most_common(1)[0][0] if counts else "NONE"


def ewma_bits(proba: np.ndarray, alpha: float, threshold: float, persistence: int) -> str:
    smooth = np.zeros(proba.shape[1], dtype=np.float64)
    fired = np.zeros(proba.shape[1], dtype=int)
    run = np.zeros(proba.shape[1], dtype=int)
    for row in proba:
        smooth = (1.0 - alpha) * smooth + alpha * row
        hit = smooth >= threshold
        run = np.where(hit, run + 1, 0)
        fired = np.where(run >= persistence, 1, fired)
    return class_from_bits(fired)


def hysteresis_bits(proba: np.ndarray, high: float, low: float) -> str:
    held = np.zeros(proba.shape[1], dtype=int)
    smooth = np.zeros(proba.shape[1], dtype=np.float64)
    for row in proba:
        smooth = 0.7 * smooth + 0.3 * row
        held = np.where(smooth >= high, 1, held)
        held = np.where(smooth < low, 0, held)
    return class_from_bits(held)


def cusum_bits(proba: np.ndarray, drift: float = 0.05, limit: float = 1.0) -> str:
    total = np.zeros(proba.shape[1], dtype=np.float64)
    fired = np.zeros(proba.shape[1], dtype=int)
    for row in proba:
        total = np.maximum(0.0, total + row - 0.5 - drift)
        fired = np.where(total >= limit, 1, fired)
    return class_from_bits(fired)


def calls_from_class_proba(proba: np.ndarray, labels: tuple[str, ...]) -> list[str]:
    index = np.argmax(proba, axis=1)
    return [labels[int(item)] for item in index]


def bit_calls(proba: np.ndarray, threshold) -> list[str]:
    cuts = np.asarray(threshold, dtype=np.float64)
    return [class_from_bits(row) for row in proba >= cuts]


def suppress(times, calls, gap_s: float) -> list[str]:
    last = {}
    output = []
    for stamp, call in zip(times, calls):
        if call == "NONE":
            output.append("NONE")
            continue
        previous = last.get(call)
        if previous is not None and float(stamp) - float(previous) < gap_s:
            output.append("NONE")
            continue
        last[call] = float(stamp)
        output.append(str(call))
    return output


def per_fault_persistence(proba: np.ndarray, thresholds, waits) -> str:
    fired = np.zeros(3, dtype=int)
    run = np.zeros(3, dtype=int)
    waits = np.asarray(waits)
    for row in proba >= np.asarray(thresholds):
        run = np.where(row, run + 1, 0)
        fired = np.where(run >= waits, 1, fired)
    return class_from_bits(fired)


def mean_then_threshold(proba: np.ndarray, threshold) -> str:
    return class_from_bits(proba.mean(axis=0) >= np.asarray(threshold))


def max_then_threshold(proba: np.ndarray, threshold) -> str:
    return class_from_bits(proba.max(axis=0) >= np.asarray(threshold))
