"""Episode decisions on an already computed window-call sequence.

These rules are for validation comparisons. They do not read future windows.
"""
from __future__ import annotations

from collections import Counter

import numpy as np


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


def first_alarm(calls, persistence: int) -> str:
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


def ewma_labels(proba: np.ndarray, labels: tuple[str, ...], alpha: float, persistence: int) -> str:
    smooth = np.zeros(proba.shape[1], dtype=np.float64)
    calls = []
    for row in proba:
        smooth = (1.0 - alpha) * smooth + alpha * row
        calls.append(labels[int(np.argmax(smooth))])
    return sticky_last(calls, persistence)


def hysteresis(proba: np.ndarray, labels: tuple[str, ...], high: float, low: float) -> str:
    """Hold a non-NONE class while its smoothed probability stays at or above `low`."""
    held = "NONE"
    smooth = np.zeros(proba.shape[1], dtype=np.float64)
    for row in proba:
        smooth = 0.7 * smooth + 0.3 * row
        if held == "NONE":
            index = int(np.argmax(smooth))
            if float(smooth[index]) >= high and labels[index] != "NONE":
                held = labels[index]
        elif float(smooth[labels.index(held)]) < low:
            held = "NONE"
    return held


def suppress_repeats(times, calls, gap_s: float) -> list[str]:
    """Drop a repeated class inside `gap_s` of its previous emission. NONE is unchanged."""
    last = {}
    output = []
    for stamp, call in zip(times, calls):
        if call == "NONE":
            output.append("NONE")
            continue
        previous = last.get(call)
        if previous is not None and float(stamp) - previous < gap_s:
            output.append("NONE")
            continue
        last[call] = float(stamp)
        output.append(str(call))
    return output
