"""End-of-hold causal features and full-episode offline features.

Neither vector contains command masks, labels, episode ids, or raw fault phase names.
"""
from __future__ import annotations

import numpy as np

NAMES = []
for _cell in range(4):
    NAMES.extend([
        f"c{_cell + 1}_dv", f"c{_cell + 1}_dv_rel", f"c{_cell + 1}_vslope",
        f"c{_cell + 1}_dt", f"c{_cell + 1}_dt_rel", f"c{_cell + 1}_tslope",
        f"c{_cell + 1}_sag", f"c{_cell + 1}_sag_rel",
    ])
GROUPS = {
    "voltage": [name for name in NAMES if name.endswith(("dv", "dv_rel", "vslope"))],
    "temperature": [name for name in NAMES if name.endswith(("dt", "dt_rel", "tslope"))],
    "load": [name for name in NAMES if "sag" in name],
}


def _slope(values: np.ndarray) -> float:
    good = np.isfinite(values)
    if int(good.sum()) < 3:
        return 0.0
    y = values[good]
    x = np.arange(len(values), dtype=np.float64)[good]
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    return float(np.dot(x, y - y.mean()) / denom)


def _sag(pulse_mv: np.ndarray) -> np.ndarray:
    """Positive when a later loaded voltage is below the earliest pulse."""
    if len(pulse_mv) < 2:
        return np.zeros(4, dtype=np.float64)
    reference = pulse_mv[0]
    later = pulse_mv[1:]
    return reference - later.min(axis=0)


def _prefix_episode(episode: dict, active_samples: int) -> dict:
    """Keep baseline plus the first `active_samples` active rows.

    Fault protocols in this dataset run for different lengths. Cutting at the
    end of the active phase would let that scheduled length enter the summary.
    """
    stage = np.asarray(episode["stage"])
    active_idx = np.flatnonzero(stage == "active")
    if len(active_idx) == 0:
        return episode
    last = int(active_idx[min(active_samples, len(active_idx)) - 1])
    return {
        **episode,
        "v": episode["v"][: last + 1],
        "temp": episode["temp"][: last + 1],
        "stage": episode["stage"][: last + 1],
        "t": episode["t"][: last + 1],
    }


def vector(episode: dict, mode: str) -> np.ndarray:
    if mode == "causal_prefix20":
        episode = _prefix_episode(episode, 20)
        mode = "causal_hold"
    voltage = np.asarray(episode["v"], dtype=np.float64)
    temp = np.asarray(episode["temp"], dtype=np.float64)
    stage = np.asarray(episode["stage"])
    if mode == "causal_hold":
        active = stage == "active"
        if active.any():
            last = int(np.flatnonzero(active)[-1])
            voltage, temp, stage = voltage[: last + 1], temp[: last + 1], stage[: last + 1]
            cutoff = episode["t"][last]
            pulses = [
                row for stamp, row in zip(episode["pulse_t"], episode["pulse_mv"])
                if isinstance(stamp, str) and isinstance(cutoff, str) and stamp <= cutoff
            ]
        else:
            pulses = episode["pulse_mv"]
    elif mode == "offline_episode":
        pulses = episode["pulse_mv"]
    else:
        raise ValueError(mode)
    base = stage == "baseline"
    region = stage == "active" if mode == "causal_hold" else np.isin(stage, ["active", "post"])
    if not base.any():
        base_v = voltage[: min(10, len(voltage))].mean(axis=0)
        base_t = np.nanmean(temp[: min(10, len(temp))], axis=0)
    else:
        base_v = voltage[base].mean(axis=0)
        base_t = np.nanmean(temp[base], axis=0)
    if not region.any():
        region_v = voltage
        region_t = temp
    else:
        region_v = voltage[region]
        region_t = temp[region]
    dv = region_v.min(axis=0) - base_v
    dt = np.nanmax(region_t, axis=0) - base_t
    dt = np.where(np.isfinite(dt), dt, 0.0)
    vslope = np.array([_slope(region_v[:, i]) for i in range(4)])
    tslope = np.array([_slope(region_t[:, i]) for i in range(4)])
    sag = _sag(np.asarray(pulses, dtype=np.float64) if pulses else np.zeros((0, 4)))
    dv_rel = dv - (dv.sum() - dv) / 3.0
    dt_rel = dt - (dt.sum() - dt) / 3.0
    sag_rel = sag - (sag.sum() - sag) / 3.0
    row = []
    for i in range(4):
        row.extend([dv[i], dv_rel[i], vslope[i], dt[i], dt_rel[i], tslope[i], sag[i], sag_rel[i]])
    return np.nan_to_num(np.asarray(row, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def matrix(episodes: list[dict], mode: str) -> np.ndarray:
    return np.vstack([vector(episode, mode) for episode in episodes])


def sequence(episode: dict, length: int = 20) -> np.ndarray:
    """First `length` active samples, baseline removed. Shape (length, 8)."""
    voltage = np.asarray(episode["v"], dtype=np.float64)
    temp = np.asarray(episode["temp"], dtype=np.float64)
    stage = np.asarray(episode["stage"])
    base = stage == "baseline"
    base_v = voltage[base].mean(axis=0) if base.any() else voltage[:1].mean(axis=0)
    base_t = np.nanmean(temp[base], axis=0) if base.any() else np.nanmean(temp[:1], axis=0)
    base_t = np.where(np.isfinite(base_t), base_t, 0.0)
    active = voltage[stage == "active"]
    active_t = temp[stage == "active"]
    if len(active) == 0:
        active, active_t = voltage, temp
    active_t = np.where(np.isfinite(active_t), active_t, base_t)
    window = np.concatenate([active - base_v, active_t - base_t], axis=1)
    if len(window) >= length:
        window = window[:length]
    else:
        pad = np.zeros((length - len(window), 8), dtype=np.float64)
        window = np.vstack([window, pad])
    return window.astype(np.float64)
