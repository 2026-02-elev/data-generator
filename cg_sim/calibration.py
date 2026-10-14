# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Calibration from measured normalized logs -- MINIMAL STUB (clearly partial).

Implemented:
  * per-cell bleed time constant tau from REST segments (no charge/discharge,
    no fault commands, VALID voltages): ln v = a - t/tau  ->  C = tau / R2;
  * per-cell capacitance from CHARGE segments with VALID INA219 current:
    C_i = integral(I - v_i/R2) dt / delta v_i.
Not implemented (reported as such): ESR, PC817 leak, thermal, ADC gain/offset,
INA219 sign/gain identification.

A parameter is only labelled CALIBRATED when the input is measured data
(source measured_*), a SHA-256 of the input files is recorded and a report is
written.  Synthetic input is accepted only as a self-consistency check and is
NEVER labelled CALIBRATED.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .export import read_jsonl
from .parameters import Param

STUB_NOTICE = "STUB: only bleed tau and capacitance are estimated; other parameters remain MODEL_ASSUMPTION"


def _files_sha256(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def _segments(records: list[dict], pred, min_len_s: float) -> list[list[dict]]:
    segs, cur = [], []
    for r in records:
        if pred(r):
            if cur and r["t_sim_s"] - cur[-1]["t_sim_s"] > 2.5:
                segs.append(cur)
                cur = []
            cur.append(r)
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return [s for s in segs if s[-1]["t_sim_s"] - s[0]["t_sim_s"] >= min_len_s]


def _rest(r) -> bool:
    return (not r["charge_commanded"] and not r["discharge_commanded"] and r["esr_command_mask"] == 0
            and r["leak_command_mask"] == 0 and not any(r["heater_pwm_command"]) and r["voltage_quality"] == "VALID"
            and all(v is not None and v > 0.05 for v in r["cell_voltage_v"]))


def _charging(r) -> bool:
    return (r["charge_commanded"] and r["current_quality"] == "VALID" and r["voltage_quality"] == "VALID"
            and r["leak_command_mask"] == 0 and all(v is not None for v in r["cell_voltage_v"]))


def calibrate(paths: list[Path], out_dir: Path, r_bleed: float = 1000.0, min_rest_s: float = 120.0,
              min_charge_s: float = 10.0) -> dict:
    files = []
    for p in paths:
        p = Path(p)
        files.extend(sorted(p.glob("*/observations.jsonl")) if p.is_dir() else [p])
    if not files:
        raise FileNotFoundError("no normalized observation files found")
    records_by_file = {f: list(read_jsonl(f)) for f in files}
    sources = sorted({r["source"] for recs in records_by_file.values() for r in recs})
    data_hash = _files_sha256(files)
    measured = bool(sources) and all(s.startswith("measured_") for s in sources)
    tau = [[] for _ in range(4)]
    cap_charge = [[] for _ in range(4)]
    for recs in records_by_file.values():
        for seg in _segments(recs, _rest, min_rest_s):
            t = np.array([r["t_sim_s"] for r in seg])
            for k in range(4):
                v = np.array([r["cell_voltage_v"][k] for r in seg])
                slope = np.polyfit(t - t[0], np.log(v), 1)[0]
                if slope < 0:
                    tau[k].append(-1.0 / slope)
        for seg in _segments(recs, _charging, min_charge_s):
            t = np.array([r["t_sim_s"] for r in seg])
            i = np.array([r["pack_current_a"] for r in seg])
            for k in range(4):
                v = np.array([r["cell_voltage_v"][k] for r in seg])
                q = np.trapezoid(i - v / r_bleed, t) if hasattr(np, "trapezoid") else np.trapz(i - v / r_bleed, t)
                dv = v[-1] - v[0]
                if dv > 0.05:
                    cap_charge[k].append(float(q / dv))
    tau_est = [float(np.median(x)) if x else None for x in tau]
    c_rest = [None if x is None else x / r_bleed for x in tau_est]
    c_chg = [float(np.median(x)) if x else None for x in cap_charge]
    run_id = f"cal-{data_hash[:12]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "calibration_report.json"
    level = "CALIBRATED" if measured else "MODEL_ASSUMPTION"
    refusal = None if measured else ("input contains non-measured sources " + str(sources) +
                                     "; synthetic data can never produce CALIBRATED parameters")
    overrides = {}
    c_vals = [c if c is not None else r for c, r in zip(c_chg, c_rest)]
    if all(c is not None for c in c_vals):
        note = "capacitance from charge segments (fallback: rest tau / R2)"
        kw = dict(calibration_run_id=run_id, calibration_data_sha256=data_hash,
                  calibration_report=str(report_path)) if measured else {}
        Param("capacitance_f", [round(c, 6) for c in c_vals], "F", level, note, per_cell=True, **kw)  # validates
        overrides["capacitance_f"] = {"value": [round(c, 6) for c in c_vals], "source_level": level,
                                      "source_note": note, **kw}
    report = {"schema_version": "cg_sim_calibration_report_v1", "status": STUB_NOTICE,
              "calibration_run_id": run_id, "input_files": [{"path": str(f), "sha256": hashlib.sha256(
                  f.read_bytes()).hexdigest()} for f in files], "data_sha256": data_hash, "input_sources": sources,
              "calibrated_label_allowed": measured, "refusal_reason": refusal,
              "method": {"rest": "per-cell log-linear fit of VALID cell voltage during rest segments "
                                 f">= {min_rest_s}s; C = tau / R2({r_bleed} ohm)",
                         "charge": f"C = integral(I - v/R2) dt / delta v over charge segments >= {min_charge_s}s"},
              "results": {"rest_segments": sum(len(x) for x in tau), "tau_bleed_s": tau_est,
                          "capacitance_from_rest_f": c_rest, "capacitance_from_charge_f": c_chg},
              "not_estimated": ["basic_esr_ohm", "g_opto", "thermal_*", "tap gain/offset", "ina219 gain/sign"],
              "parameter_overrides": overrides}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda x: None))
    return report

