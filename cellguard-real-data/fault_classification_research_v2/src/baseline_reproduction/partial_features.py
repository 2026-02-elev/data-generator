"""Team feature formulas that can be computed without saved coefficients.

z statistics here come from a train-only residual fit. They are not the team's
saved residual, and missing coefficients are not replaced with zeros inside a
vector that is then called the team model.
"""
from __future__ import annotations

import numpy as np

SENSOR_PARTS = ("max_jump_mv", "temp_dev_c", "temp_valid", "temp_rise_c", "v_mean")
EXCLUDED_TEAM_FEATURES = (
    "z_mean", "z_std", "z_min", "z_max",
    "rest_slope_mv_s", "has_rest", "load_offset_mv", "has_load",
    "frac_charge", "frac_discharge", "abs_current_a", "current_valid",
)


def relative(values: np.ndarray) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=np.float64)
    for index in range(values.shape[1]):
        others = np.delete(values, index, axis=1)
        with np.errstate(all="ignore"):
            mean = np.nanmean(others, axis=1)
        out[:, index] = values[:, index] - mean
    return out


def sensor_partial(voltage: np.ndarray, temp: np.ndarray) -> np.ndarray:
    """Per-cell features that match the team formulas and do not need regime or current.

    Returns shape (4, 5). Current is omitted rather than stored as a measured 0 A.
    """
    delta_mv = relative(voltage) * 1000.0
    temp_delta = relative(temp)
    rows = np.zeros((4, len(SENSOR_PARTS)), dtype=np.float64)
    for cell in range(4):
        jumps = np.abs(np.diff(delta_mv[:, cell]))
        finite_temp = np.isfinite(temp_delta[:, cell])
        voltage_cell = voltage[:, cell]
        finite_voltage = np.isfinite(voltage_cell)
        rows[cell, 0] = float(np.nanmax(jumps)) if np.isfinite(jumps).any() else 0.0
        rows[cell, 1] = float(temp_delta[finite_temp, cell].mean()) if finite_temp.any() else 0.0
        rows[cell, 2] = float(finite_temp.mean())
        rows[cell, 3] = (
            float(temp_delta[finite_temp, cell][-1] - temp_delta[finite_temp, cell][0])
            if int(finite_temp.sum()) >= 2 else 0.0
        )
        rows[cell, 4] = float(voltage_cell[finite_voltage].mean()) if finite_voltage.any() else 0.0
    return np.nan_to_num(rows, nan=0.0, posinf=0.0, neginf=0.0)


def z_stats(z_slice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Window residual stats and the fraction of finite residual samples, per cell."""
    stats = np.zeros((4, 4), dtype=np.float64)
    valid = np.zeros(4, dtype=np.float64)
    for cell in range(4):
        column = z_slice[:, cell]
        finite = column[np.isfinite(column)]
        valid[cell] = float(np.isfinite(column).mean()) if len(column) else 0.0
        if len(finite):
            stats[cell] = [float(finite.mean()), float(finite.std()), float(finite.min()), float(finite.max())]
    return stats, valid


def fit_train_baseline_residual(episodes: dict) -> dict:
    """Fit one regime on train baseline steps. State resets only after a gap over 2.5 s."""
    order = sorted(
        (episode for episode in episodes.values() if episode["t"]),
        key=lambda episode: episode["t"][0],
    )
    design = [[] for _ in range(4)]
    target = [[] for _ in range(4)]
    previous = None
    for episode in order:
        clock = np.asarray(episode["t"], dtype=np.float64)
        voltage = np.asarray(episode["v"], dtype=np.float64)
        for index in range(len(clock)):
            sample = voltage[index]
            if not np.isfinite(sample).all():
                previous = None
                continue
            if previous is not None and clock[index] - previous[0] <= 2.5:
                change = sample - previous[1]
                others = (change.sum() - change) / 3.0
                if episode["split"] == "train" and episode["stage"][index] == "baseline":
                    for cell in range(4):
                        design[cell].append((float(others[cell]), float(previous[1][cell]), 1.0))
                        target[cell].append(float(change[cell]))
            previous = (float(clock[index]), sample.copy())
    coef = np.zeros((4, 3), dtype=np.float64)
    std = np.ones(4, dtype=np.float64)
    counts = []
    for cell in range(4):
        rows = np.asarray(design[cell], dtype=np.float64)
        observed = np.asarray(target[cell], dtype=np.float64)
        counts.append(int(len(observed)))
        if len(observed) < 30:
            continue
        solved, *_ = np.linalg.lstsq(rows, observed, rcond=None)
        coef[cell] = solved
        residual = observed - rows @ solved
        sigma = float(residual.std())
        std[cell] = sigma if sigma > 1e-6 else 1.0
    previous = None
    for episode in order:
        clock = np.asarray(episode["t"], dtype=np.float64)
        voltage = np.asarray(episode["v"], dtype=np.float64)
        residual = np.full_like(voltage, np.nan)
        for index in range(len(clock)):
            sample = voltage[index]
            if not np.isfinite(sample).all():
                previous = None
                continue
            if previous is not None and clock[index] - previous[0] <= 2.5:
                change = sample - previous[1]
                others = (change.sum() - change) / 3.0
                features = np.stack([others, previous[1], np.ones(4)], axis=1)
                expected = (features * coef).sum(axis=1)
                residual[index] = np.clip((change - expected) / std, -50.0, 50.0)
            previous = (float(clock[index]), sample.copy())
        episode["z"] = residual
    return {
        "status": "TRAIN_ONLY_SINGLE_REGIME",
        "not_team_weights": True,
        "regimes_fit": ["baseline_only"],
        "missing_team_regimes": ["charge", "discharge", "transition"],
        "use_current": False,
        "train_baseline_rows": counts,
        "residual_std_v": std.tolist(),
    }
