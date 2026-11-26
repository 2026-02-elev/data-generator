"""Post-hoc windows that start at a known fault onset.

Short episodes are omitted. They are not padded, because a pad of zeros would
make duration visible as a block of missing samples.
"""
from __future__ import annotations

import numpy as np

from causal_features.windows import window_vector


def slice_after_onset(clock: np.ndarray, onset: float, horizon: float, max_gap_s: float = 2.5):
    limit = onset + horizon
    index = np.flatnonzero((clock > onset) & (clock <= limit + 1e-9))
    if len(index) < 5:
        return None
    start, stop = int(index[0]), int(index[-1])
    if clock[stop] < limit - 1.5:
        return None
    if clock[stop] - clock[start] < horizon - 1.5:
        return None
    segment = clock[start:stop + 1]
    if len(segment) >= 2 and float(np.max(np.diff(segment))) > max_gap_s:
        return None
    return start, stop


def vector_after_onset(episode: dict, onset: float, horizon: float):
    clock = np.asarray(episode["t"], dtype=np.float64)
    bounds = slice_after_onset(clock, onset, horizon)
    if bounds is None:
        return None
    start, stop = bounds
    voltage = np.asarray(episode["v"], dtype=np.float64)
    temp = np.asarray(episode["temp"], dtype=np.float64)
    return window_vector(clock[start:stop + 1], voltage[start:stop + 1], temp[start:stop + 1])
