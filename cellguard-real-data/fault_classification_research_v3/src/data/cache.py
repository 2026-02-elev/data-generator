"""Causal window cache. The zip path is never written into the cache manifest."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

V2_SRC = Path(__file__).resolve().parents[3] / "fault_classification_research_v2" / "src"
V2_SRC_STR = str(V2_SRC)
sys.path.insert(0, V2_SRC_STR)

from baseline_reproduction.partial_features import fit_train_baseline_residual, sensor_partial, z_stats  # noqa: E402
from causal_features.windows import NAMES, window_vector  # noqa: E402
from common.dataset import stream_episodes  # noqa: E402
from run_v2 import FAULTS, alignment_report, bits_at  # noqa: E402

_v3_src = str(Path(__file__).resolve().parents[1])
while V2_SRC_STR in sys.path:
    sys.path.remove(V2_SRC_STR)
sys.path.append(V2_SRC_STR)
if _v3_src in sys.path:
    sys.path.remove(_v3_src)
sys.path.insert(0, _v3_src)

LENGTHS = (5, 10, 15, 20, 30, 45, 60)
EXPECTED_SHA = "bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073"


def index_windows(episode: dict, window_s: float, stride_s: float = 1.0, max_gap_s: float = 2.5):
    clock = np.asarray(episode["t"], dtype=np.float64)
    if len(clock) < 5:
        return
    start = 0
    next_end = clock[0] + window_s
    for end in range(len(clock)):
        if clock[end] + 1e-9 < next_end:
            continue
        while start < end and clock[start] <= clock[end] - window_s:
            start += 1
        if clock[end] - clock[start] < window_s - 1.5:
            next_end = clock[end] + stride_s
            continue
        segment = clock[start:end + 1]
        if len(segment) >= 2 and float(np.max(np.diff(segment))) > max_gap_s:
            next_end = clock[end] + stride_s
            continue
        yield float(clock[end]), start, end
        next_end = clock[end] + stride_s


def _slope(clock: np.ndarray, values: np.ndarray) -> float:
    good = np.isfinite(values)
    if int(good.sum()) < 3:
        return 0.0
    x = clock[good] - clock[good].mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    y = values[good]
    return float(np.dot(x, y - y.mean()) / denom)


def _sequence(clock, voltage, temp, steps: int = 20) -> np.ndarray:
    choice = np.linspace(0, len(clock) - 1, min(steps, len(clock))).astype(int)
    frame = np.concatenate([voltage[choice], np.nan_to_num(temp[choice], nan=0.0)], axis=1)
    out = np.zeros((steps, 8), dtype=np.float32)
    out[: len(choice)] = frame
    if len(choice) < steps:
        out[len(choice):] = out[len(choice) - 1]
    return out


def _extras(clock, voltage, temp, stage) -> np.ndarray:
    last = voltage[-1]
    order = np.argsort(last)
    rank = np.empty(4, dtype=np.float64)
    rank[order] = np.arange(4)
    second = []
    ewma = []
    robust = []
    short = []
    for cell in range(4):
        series = voltage[:, cell]
        delta = np.diff(series)
        second.append(float(np.diff(delta).mean()) if len(delta) >= 2 else 0.0)
        smooth = series[0]
        for value in series[1:]:
            smooth = 0.7 * smooth + 0.3 * value
        ewma.append(float(smooth - series[0]))
        center = float(np.median(series))
        mad = float(np.median(np.abs(series - center)))
        scale = 1.4826 * mad if mad > 1e-9 else 1.0
        robust.append(float((series[-1] - center) / scale))
        mask = clock > clock[-1] - 5.0
        short.append(_slope(clock[mask], series[mask]) if int(mask.sum()) >= 3 else _slope(clock, series))
    stage = np.asarray(stage)
    frac = np.asarray([
        float(np.mean(stage == "baseline")),
        float(np.mean(stage == "active")),
        float(np.mean(stage == "post")),
    ])
    return np.concatenate([rank, np.asarray(second), np.asarray(ewma), np.asarray(robust), np.asarray(short), frac])


EXTRA_NAMES = (
    [f"rank_c{i}" for i in range(1, 5)]
    + [f"accel_c{i}" for i in range(1, 5)]
    + [f"ewma_c{i}" for i in range(1, 5)]
    + [f"robust_c{i}" for i in range(1, 5)]
    + [f"short_slope_c{i}" for i in range(1, 5)]
    + ["frac_baseline", "frac_active", "frac_post"]
)
AUDIT_EXTRA = {"frac_baseline", "frac_active", "frac_post"}


def load_episodes(zip_path: str):
    episodes, extra = stream_episodes(zip_path)
    if extra["audit"]["sha256"] != EXPECTED_SHA:
        raise SystemExit("dataset sha256 mismatch")
    residual = fit_train_baseline_residual(episodes)
    return episodes, extra, residual


def build_windows(episodes: dict, window_s: float, with_sequence: bool):
    packed = []
    for eid, episode in episodes.items():
        if not episode["t"]:
            continue
        clock = np.asarray(episode["t"], dtype=np.float64)
        voltage = np.asarray(episode["v"], dtype=np.float64)
        temp = np.asarray(episode["temp"], dtype=np.float64)
        stage = np.asarray(episode["stage"])
        residual = np.asarray(episode.get("z", np.full_like(voltage, np.nan)), dtype=np.float64)
        rows, extra_rows, partial_rows, z_rows, seq_rows, times, bits = [], [], [], [], [], [], []
        for t_end, start, stop in index_windows(episode, window_s):
            segment_t = clock[start:stop + 1]
            segment_v = voltage[start:stop + 1]
            segment_temp = temp[start:stop + 1]
            label = bits_at(episode, t_end)
            rows.append(window_vector(segment_t, segment_v, segment_temp))
            extra_rows.append(_extras(segment_t, segment_v, segment_temp, stage[start:stop + 1]))
            partial_rows.append(sensor_partial(segment_v, segment_temp).reshape(-1))
            stats, valid = z_stats(residual[start:stop + 1])
            z_rows.append(np.concatenate([stats.reshape(-1), valid]))
            if with_sequence:
                seq_rows.append(_sequence(segment_t, segment_v, segment_temp))
            times.append(t_end)
            bits.append(label if label is not None else (-1, -1, -1))
        if not rows:
            continue
        gaps = np.diff(clock)
        packed.append({
            "id": eid,
            "split": episode["split"],
            "y": episode["y"],
            "session": eid.split(":")[0],
            "t": np.asarray(times, dtype=np.float64),
            "x": np.vstack(rows).astype(np.float32),
            "extra": np.vstack(extra_rows).astype(np.float32),
            "partial": np.vstack(partial_rows).astype(np.float32),
            "z": np.vstack(z_rows).astype(np.float32),
            "seq": np.stack(seq_rows).astype(np.float32) if seq_rows else None,
            "bits": np.asarray(bits, dtype=np.int8),
            "duration_s": float(clock[-1] - clock[0]),
            "n_telemetry": int(len(clock)),
            "active_count": int(np.sum(stage == "active")),
            "max_gap_s": float(gaps.max()) if len(gaps) else 0.0,
            "fault_cells": list(episode.get("fault_cells") or []),
            "n_onsets": int(len(episode.get("onsets") or [])),
            "onset_cells": [item.get("cell") for item in episode.get("onsets") or []],
        })
    return packed


def dataset_audit(episodes: dict, extra: dict, packed: list[dict], alignment: dict) -> dict:
    from collections import Counter
    counts = Counter(episode["y"] for episode in episodes.values())
    splits = Counter(episode["split"] for episode in episodes.values())
    single = {"NONE", "ESR", "LEAK", "HEAT"}
    single_splits = Counter(episode["split"] for episode in episodes.values() if episode["y"] in single)
    sessions = Counter(item["session"] for item in packed)
    return {
        "sha256": extra["audit"]["sha256"],
        "record_counts": extra["audit"]["record_counts"],
        "episodes": len(episodes),
        "class_counts": dict(counts),
        "split_counts": dict(splits),
        "single_by_split": dict(single_splits),
        "sessions": len(sessions),
        "pack_current_used": False,
        "loaded_alignment": alignment,
        "feature_names_32": NAMES,
        "fault_order": list(FAULTS),
        "windows_built": len(packed),
        "commanded_injection_limit": "Labels are commanded fault combinations, not independently verified natural faults.",
    }
