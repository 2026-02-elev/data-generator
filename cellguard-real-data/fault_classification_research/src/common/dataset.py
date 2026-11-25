"""Stream the fault zip. The gzip member is not written to disk."""
from __future__ import annotations

import gzip
import hashlib
import json
import zipfile
from collections import Counter

import numpy as np

FAULT_PHASES = {"stim_esr", "stim_leak", "stim_heat", "compound", "esr_injection"}


def stage_of(phase: str) -> str:
    if phase == "baseline":
        return "baseline"
    if phase == "post":
        return "post"
    if phase == "hold" or phase in FAULT_PHASES:
        return "active"
    return "ignore"


def stream_episodes(zip_path: str) -> tuple[dict, dict]:
    """Return episode arrays and an audit that does not include the local path."""
    digest = hashlib.sha256()
    counts = Counter()
    episodes: dict[str, dict] = {}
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
                if kind not in {"telemetry", "loaded_sample"}:
                    continue
                label = record.get("label") or {}
                eid = label.get("episode_id")
                if not eid:
                    continue
                episode = episodes.setdefault(eid, {
                    "split": label.get("split"),
                    "y": label.get("episode_class"),
                    "shape": label.get("episode_shape"),
                    "fault_cells": label.get("episode_fault_cells") or [],
                    "t": [], "v": [], "temp": [], "ok": [], "stage": [],
                    "pulse_t": [], "pulse_mv": [],
                })
                if kind == "telemetry":
                    voltages = record.get("cell_voltage_v") or []
                    if len(voltages) != 4 or any(value is None for value in voltages):
                        counts["telemetry_voltage_missing"] += 1
                        continue
                    quality = record.get("temperature_quality") or ["INVALID"] * 4
                    temp = []
                    ok = []
                    for value, flag in zip(record.get("cell_temperature_c") or [None] * 4, quality):
                        valid = flag == "VALID" and value is not None
                        temp.append(float(value) if valid else np.nan)
                        ok.append(valid)
                    episode["t"].append(record.get("timestamp_utc"))
                    episode["v"].append([float(x) for x in record["cell_voltage_v"]])
                    episode["temp"].append(temp)
                    episode["ok"].append(ok)
                    episode["stage"].append(stage_of(str(record.get("phase") or "")))
                else:
                    details = record.get("details") or {}
                    cells = details.get("cells_mv")
                    if not cells or len(cells) != 4 or any(value is None for value in cells):
                        counts["loaded_sample_missing"] += 1
                        continue
                    episode["pulse_t"].append(record.get("timestamp_utc"))
                    episode["pulse_mv"].append([float(x) for x in cells])
    audit = {
        "sha256": digest.hexdigest(),
        "record_counts": dict(counts),
        "episodes": len(episodes),
        "pack_current_used": False,
        "fault_phase_values_exposed_to_model": False,
    }
    return episodes, audit
