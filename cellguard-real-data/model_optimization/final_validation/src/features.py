"""Ren landmark features used by Extra Trees V2.

The formulas match the V2 runner. They use only the history passed in, which must already end at the prediction time.
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "soh", "soh_slope", "esr_ratio", "esr_slope", "cycle_k",
    "soh_slope_50", "soh_slope_100", "soh_slope_500", "soh_curvature",
    "esr_slope_50", "cap_drop", "soh_std", "log10_cycle", "slope_gap_50_500",
]
WINDOW = 200
BASELINE_N = 10
MIN_POINTS = BASELINE_N + 3


def _baseline(values: np.ndarray) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)[:BASELINE_N]))


def _slope(cycle: np.ndarray, values: np.ndarray, window: float) -> float:
    recent = cycle >= cycle[-1] - window
    if int(recent.sum()) < 3:
        return 0.0
    t = cycle[recent] / 1000.0
    if float(np.ptp(t)) <= 0:
        return 0.0
    try:
        return float(np.polyfit(t, values[recent], 1)[0])
    except Exception:
        return 0.0


def landmark_features(cycle, capacitance_f, esr_ohm) -> np.ndarray:
    cycle = np.asarray(cycle, dtype=np.float64)
    cap = np.asarray(capacitance_f, dtype=np.float64)
    esr = np.asarray(esr_ohm, dtype=np.float64)
    if not (len(cycle) == len(cap) == len(esr)):
        raise ValueError("cycle, capacitance_f, and esr_ohm must have the same length")
    if len(cycle) < MIN_POINTS:
        raise ValueError(f"at least {MIN_POINTS} observations are required")
    if not np.isfinite(cycle).all() or not np.isfinite(cap).all() or not np.isfinite(esr).all():
        raise ValueError("features cannot be computed from NaN or Inf")
    if np.any(np.diff(cycle) <= 0):
        raise ValueError("cycle must be strictly increasing")
    c0, r0 = _baseline(cap), _baseline(esr)
    if c0 == 0 or r0 == 0:
        raise ValueError("baseline capacitance and ESR must be non-zero")
    soh = cap / c0
    ratio = esr / r0
    recent = cycle >= cycle[-1] - WINDOW
    t = cycle[recent] / 1000.0
    soh_slope = _slope(cycle, soh, WINDOW)
    esr_slope = _slope(cycle, ratio, WINDOW)
    soh_now = float(np.median(soh[recent][-BASELINE_N:]))
    ratio_now = float(np.median(ratio[recent][-BASELINE_N:]))
    curvature = 0.0
    if int(recent.sum()) >= 4 and float(np.ptp(t)) > 0:
        curvature = float(np.polyfit(t, soh[recent], 2)[0])
    slope_50 = _slope(cycle, soh, 50)
    slope_500 = _slope(cycle, soh, 500)
    return np.array([
        soh_now, soh_slope, ratio_now, esr_slope, float(cycle[-1]) / 1000.0,
        slope_50, _slope(cycle, soh, 100), slope_500, curvature,
        _slope(cycle, ratio, 50), 1.0 - soh_now, float(np.std(soh[recent])),
        float(np.log10(max(float(cycle[-1]), 1.0))), slope_50 - slope_500,
    ], dtype=np.float64)
