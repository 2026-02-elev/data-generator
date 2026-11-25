"""Disk guard shared by the V2 runners. Never opens raw.rar."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")


def _default(value):
    import numpy as np

    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def check_disk() -> dict:
    usage = shutil.disk_usage("D:\\")
    fraction = usage.free / usage.total
    payload = {
        "drive": "D:",
        "free_bytes": usage.free,
        "total_bytes": usage.total,
        "free_fraction": fraction,
        "raw_rar_opened": False,
        "xls_opened": False,
        "filesystem_repair_ran": False,
        "stop_if_free_fraction_below": 0.20,
    }
    write_json(HERE / "results" / "safety.json", payload)
    if fraction < 0.20:
        raise SystemExit(f"D: free fraction {fraction:.3f} is below 0.20. Stopping before any heavy work.")
    return payload


def update_status(item: str, status: str, **extra) -> None:
    path = HERE / "results" / "experiment_status.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current[item] = {"status": status, **extra}
    write_json(path, current)
