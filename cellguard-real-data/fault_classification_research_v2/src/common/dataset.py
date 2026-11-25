"""Stream the fault zip. The gzip member is not written out and the local path is not stored."""
from __future__ import annotations

import gzip
import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime

import numpy as np

FAULT_PHASES = {"stim_esr", "stim_leak", "stim_heat", "compound", "esr_injection"}
FAULTS = ("ESR", "HEAT", "LEAK")


def to_seconds(value) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def stage_of(phase: str) -> str:
    if phase == "baseline":
        return "baseline"
    if phase == "post":
        return "post"
    if phase == "hold" or phase in FAULT_PHASES:
        return "active"
    return "ignore"


def stream_episodes(zip_path: str) -> tuple[dict, dict]:
    digest = hashlib.sha256()
    counts = Counter()
    episodes: dict[str, dict] = {}
    events = []
    pulses = []
    with zipfile.ZipFile(zip_path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".jsonl.gz")]
        if len(names) != 1:
            raise RuntimeError(f"expected one jsonl.gz member, found {names}")
        with archive.open(names[0]) as raw, gzip.GzipFile(fileobj=raw) as gz:
            for line in gz:
                digest.update(line)
                record = json.loads(line)
                kind = record.get("record_type")
                counts[kind] += 1
                if kind == "fault_event":
                    when = to_seconds(record.get("occurred_at"))
                    fault = str(record.get("fault_type") or "").upper()
                    details = record.get("details") or {}
                    if when is not None and fault in FAULTS:
                        events.append({
                            "t": when,
                            "fault": fault,
                            "cell": details.get("cell", details.get("cell_id", record.get("cell_id"))),
                            "nano_ms": details.get("nano_ms"),
                        })
                    continue
                if kind == "loaded_sample":
                    details = record.get("details") or {}
                    cells = details.get("cells_mv")
                    if cells and len(cells) == 4 and all(value is not None for value in cells):
                        pulses.append({
                            "nano_ms": details.get("nano_ms"),
                            "mv": [float(value) for value in cells],
                            "utc": record.get("timestamp_utc"),
                        })
                    continue
                if kind != "telemetry":
                    continue
                label = record.get("label") or {}
                eid = label.get("episode_id")
                voltages = record.get("cell_voltage_v") or []
                if not eid or len(voltages) != 4 or any(value is None for value in voltages):
                    if eid and (len(voltages) != 4 or any(value is None for value in voltages)):
                        counts["telemetry_voltage_missing"] += 1
                    continue
                when = to_seconds(record.get("timestamp_utc"))
                if when is None:
                    counts["telemetry_time_missing"] += 1
                    continue
                quality = record.get("temperature_quality") or ["INVALID"] * 4
                temp = []
                for value, flag in zip(record.get("cell_temperature_c") or [None] * 4, quality):
                    temp.append(float(value) if flag == "VALID" and value is not None else np.nan)
                episode = episodes.setdefault(eid, {
                    "split": label.get("split"),
                    "y": label.get("episode_class"),
                    "shape": label.get("episode_shape"),
                    "fault_cells": label.get("episode_fault_cells") or [],
                    "t": [], "v": [], "temp": [], "stage": [],
                })
                episode["t"].append(when)
                episode["v"].append([float(value) for value in voltages])
                episode["temp"].append(temp)
                episode["stage"].append(stage_of(str(record.get("phase") or "")))
    assigned = 0
    for episode in episodes.values():
        if not episode["t"]:
            episode["onsets"] = []
            continue
        lo, hi = episode["t"][0] - 1.0, episode["t"][-1] + 1.0
        episode["onsets"] = [event for event in events if lo <= event["t"] <= hi]
        assigned += len(episode["onsets"])
    nano_pairs = [(event["nano_ms"], event["t"]) for event in events if isinstance(event["nano_ms"], (int, float))]
    audit = {
        "sha256": digest.hexdigest(),
        "record_counts": dict(counts),
        "episodes": len(episodes),
        "fault_events_usable": len(events),
        "fault_events_assigned": assigned,
        "loaded_samples_with_mv": len(pulses),
        "loaded_utc_present": int(sum(isinstance(row["utc"], str) for row in pulses)),
        "nano_pairs": len(nano_pairs),
        "pack_current_used": False,
    }
    return episodes, {"audit": audit, "pulses": pulses, "nano_pairs": nano_pairs}
