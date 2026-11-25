"""Causal fixed-duration windows. A window ending at time t uses only samples at or before t."""
from __future__ import annotations

import numpy as np

NAMES = []
for _cell in range(1, 5):
    NAMES.extend([
        f"c{_cell}_v_mean", f"c{_cell}_v_std", f"c{_cell}_v_delta", f"c{_cell}_v_slope",
        f"c{_cell}_v_delta_rel", f"c{_cell}_t_rise", f"c{_cell}_t_rise_rel", f"c{_cell}_t_valid",
    ])


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    good = np.isfinite(y)
    if int(good.sum()) < 3:
        return 0.0
    x = t[good] - t[good].mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    values = y[good]
    return float(np.dot(x, values - values.mean()) / denom)


def window_vector(t: np.ndarray, v: np.ndarray, temp: np.ndarray) -> np.ndarray:
    delta = v[-1] - v[0]
    delta_rel = delta - (delta.sum() - delta) / 3.0
    rise = []
    valid = []
    for cell in range(4):
        good = np.isfinite(temp[:, cell])
        valid.append(float(good.mean()))
        rise.append(float(temp[good, cell][-1] - temp[good, cell][0]) if int(good.sum()) >= 2 else 0.0)
    rise = np.asarray(rise)
    rise_rel = rise - (rise.sum() - rise) / 3.0
    row = []
    for cell in range(4):
        row.extend([
            float(v[:, cell].mean()),
            float(v[:, cell].std()),
            float(delta[cell]),
            _slope(t, v[:, cell]),
            float(delta_rel[cell]),
            float(rise[cell]),
            float(rise_rel[cell]),
            valid[cell],
        ])
    return np.nan_to_num(np.asarray(row, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def iter_windows(episode: dict, window_s: float, stride_s: float, max_gap_s: float = 2.5):
    t = np.asarray(episode["t"], dtype=np.float64)
    v = np.asarray(episode["v"], dtype=np.float64)
    temp = np.asarray(episode["temp"], dtype=np.float64)
    if len(t) < 5:
        return
    start = 0
    next_end = t[0] + window_s
    for end in range(len(t)):
        if t[end] + 1e-9 < next_end:
            continue
        while start < end and t[start] <= t[end] - window_s:
            start += 1
        # start is the first sample inside the open-closed window
        lo = start
        if t[end] - t[lo] < window_s - 1.5:
            next_end = t[end] + stride_s
            continue
        segment_t = t[lo:end + 1]
        if len(segment_t) >= 2 and float(np.max(np.diff(segment_t))) > max_gap_s:
            next_end = t[end] + stride_s
            continue
        yield t[end], window_vector(segment_t, v[lo:end + 1], temp[lo:end + 1])
        next_end = t[end] + stride_s
