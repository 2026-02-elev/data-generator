# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Dataset validation (JSON Schema + semantic checks) and physics self-checks.

JSON Schema cannot express conservation laws, causality, leakage or null
semantics, so those are checked here.  Results are PASS / FAIL / WARN per check.
"""
from __future__ import annotations

import copy
import json
import math
import re
from datetime import timedelta
from pathlib import Path

from jsonschema import Draft202012Validator

from . import protocol as P
from .electrical import anchors
from .export import read_jsonl
from .normalize import parse_epoch

SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
RFC3339 = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")

# Fields that exist only in the truth layer and must never appear in observations
TRUTH_ONLY_FIELDS = {"v_cap_internal_v", "v_cap_internal", "cell_temp_true_c", "cell_temp_true", "i_pack_true_a",
                     "i_pack_true", "effective_esr_ohm", "effective_esr", "modeled_switch_state", "i_bleed_a",
                     "i_leak_extra_a", "i_cap_a", "ntc_node_temp_true_c", "v_tap_terminal_v", "p_heater_w",
                     "sensor_fault_state", "virtual_controller_state", "label_ambiguous"}


def load_schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


def validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(load_schema(name))


class Checks:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, ok: bool | None, detail="", warn: bool = False) -> None:
        status = "SKIP" if ok is None else ("PASS" if ok else ("WARN" if warn else "FAIL"))
        self.items.append({"check": name, "status": status, "detail": detail})

    @property
    def failed(self) -> list:
        return [c for c in self.items if c["status"] == "FAIL"]


def _schema_check(checks: Checks, name: str, schema: str, records, limit: int = 5) -> int:
    v = validator(schema)
    n = bad = 0
    msgs = []
    for rec in records:
        n += 1
        errs = list(v.iter_errors(rec))
        ts = rec.get("timestamp_utc")
        if ts is not None and not RFC3339.match(str(ts)):
            errs.append(f"timestamp_utc not RFC3339: {ts}")
        if errs:
            bad += 1
            if len(msgs) < limit:
                msgs.append(str(errs[0])[:300] if not isinstance(errs[0], str) else errs[0])
    checks.add(name, bad == 0, f"{n} records, {bad} invalid" + (f"; e.g. {msgs}" if msgs else ""))
    return n


def find_runs(path: Path) -> list[Path]:
    path = Path(path)
    if (path / "manifest.json").exists():
        return [path]
    return sorted(p.parent for p in path.glob("*/manifest.json"))


def validate_run(run_dir: Path) -> dict:
    checks = Checks()
    man = json.loads((run_dir / "manifest.json").read_text())
    errs = list(validator("run_manifest_v1.schema.json").iter_errors(man))
    checks.add("manifest_schema", not errs, str(errs[0])[:300] if errs else "ok")
    checks.add("manifest_status_complete", man.get("status") == "complete", man.get("status"))
    if man.get("status") != "complete":
        return {"run_id": man.get("run_id"), "checks": checks.items}
    qr = json.loads((run_dir / "quality_report.json").read_text())
    obs_path, ev_path, tr_path = run_dir / "observations.jsonl", run_dir / "events.jsonl", run_dir / "truth.jsonl"
    epoch = parse_epoch(man["fixed_epoch_utc"])
    duration = man["duration_s"]

    # ---- file integrity
    from .export import file_sha256
    bad = [f for f, info in man["files"].items() if file_sha256(run_dir / f) != info["sha256"]]
    checks.add("file_hashes_match_manifest", not bad, f"mismatch: {bad}" if bad else "all files match")

    # ---- schemas
    n_obs = _schema_check(checks, "observations_schema_normalized_sample_v1", "normalized_sample_v1.schema.json",
                          read_jsonl(obs_path))
    _schema_check(checks, "events_schema_fault_event_v1", "fault_event_v1.schema.json", read_jsonl(ev_path))
    n_truth = _schema_check(checks, "truth_schema_truth_record_v1", "truth_record_v1.schema.json", read_jsonl(tr_path))

    # ---- observation semantics
    leak, inv, nulls, ts_bad, mono, both_cmd, ina_future, cfg = [], 0, [], 0, 0, 0, 0, 0
    prev_t = None
    for r in read_jsonl(obs_path):
        extra = TRUTH_ONLY_FIELDS & set(r) | {k for k in r if k.startswith("target_") or k.startswith("truth")}
        if extra:
            leak.append(sorted(extra))
        if r["source"] != "synthetic" or r["physical_fault_verified"] or r["physical_harness_verified"]:
            inv += 1
        if r.get("config_hash") != man["config_hash"]:
            cfg += 1
        exp_ts = epoch + timedelta(microseconds=int(round(r["t_sim_s"] * 1e6)))
        if parse_epoch(r["timestamp_utc"]) != exp_ts.replace(microsecond=exp_ts.microsecond // 1000 * 1000):
            ts_bad += 1
        if prev_t is not None and r["t_sim_s"] <= prev_t:
            mono += 1
        prev_t = r["t_sim_s"]
        if r["charge_commanded"] and r["discharge_commanded"]:
            both_cmd += 1
        for k in range(4):
            if (r["cell_temperature_c"][k] is None) != (r["temperature_quality"][k] != "VALID"):
                nulls.append(("temperature", r["t_sim_s"], k + 1))
        if (r["pack_current_a"] is None) != (r["current_quality"] != "VALID"):
            nulls.append(("current", r["t_sim_s"]))
        if r["record_status"] == "MISSING_TELEMETRY":
            if any(x is not None for x in r["cell_voltage_v"] + r["cell_temperature_c"]) or \
                    r["voltage_quality"] != "MISSING":
                nulls.append(("missing_not_null", r["t_sim_s"]))
        elif r["voltage_quality"] == "VALID" and any(v is None for v in r["cell_voltage_v"]):
            nulls.append(("voltage_null_but_valid", r["t_sim_s"]))
        if r["ina219_sampled_utc"] is not None and parse_epoch(r["ina219_sampled_utc"]) > parse_epoch(r["timestamp_utc"]):
            ina_future += 1
    checks.add("no_truth_fields_in_observations", not leak, f"leaked: {leak[:3]}" if leak else "none")
    checks.add("invariant_source_synthetic_and_unverified", inv == 0, f"{inv} violating records")
    checks.add("config_hash_consistent", cfg == 0, f"{cfg} records with other config_hash")
    checks.add("timestamps_rfc3339_consistent_with_t_sim", ts_bad == 0, f"{ts_bad} mismatches")
    checks.add("timestamps_strictly_increasing_unique", mono == 0, f"{mono} non-increasing")
    checks.add("no_simultaneous_charge_discharge_command", both_cmd == 0, f"{both_cmd} records")
    checks.add("null_semantics_no_zero_fill", not nulls, f"{len(nulls)} problems e.g. {nulls[:3]}")
    checks.add("ina219_join_uses_no_future_samples", ina_future == 0, f"{ina_future} records")

    # ---- sample counts 5 Hz -> 1 Hz
    c = qr["counts"]
    boots = c["nano_boots"]
    exp_tel = int(math.floor(duration + 1e-9)) + 1
    taken = c["nano_samples"] + c["nano_samples_dropped"]
    ok5 = taken == c["expected_nano_samples_5hz"] if boots == 1 else taken <= c["expected_nano_samples_5hz"]
    checks.add("nano_samples_5hz", ok5, f"taken={taken} expected={c['expected_nano_samples_5hz']} boots={boots}")
    ratio_ok = abs(taken - (5 * (c["telemetry_ticks"] - boots) + boots)) <= 4 * boots
    checks.add("telemetry_is_every_5th_sample", ratio_ok, f"samples={taken} telemetry_ticks={c['telemetry_ticks']}")
    checks.add("observation_count_1hz", abs(n_obs - exp_tel) <= boots, f"observations={n_obs} expected~{exp_tel}")
    exp_truth = int(math.floor(duration / man["truth_period_s"] + 1e-9)) + 1
    checks.add("truth_count", n_truth == exp_truth, f"truth={n_truth} expected={exp_truth}")

    # ---- physics from truth
    neg, heater_path, i_pos_cells = 0, 0, 0
    for t in read_jsonl(tr_path):
        if min(t["v_cap_internal_v"]) < 0:
            neg += 1
        for k in range(4):
            resid = t["i_cap_a"][k] - (t["i_pack_true_a"] - t["i_bleed_a"][k] - t["i_leak_extra_a"][k]
                                       - t.get("i_internal_leak_a", [0] * 4)[k])
            if abs(resid) > 5e-9:
                heater_path += 1
        sw = t["modeled_switch_state"]
        if sw["charge_mos"] and sw["discharge_mos"]:
            i_pos_cells += 1
    checks.add("truth_cell_voltage_never_negative", neg == 0, f"{neg} records")
    checks.add("heater_not_in_cell_current_path", heater_path == 0,
               "i_cap = i_series - i_bleed - i_leak - i_int holds for every record (no 47R term)")
    checks.add("truth_no_simultaneous_charge_discharge", i_pos_cells == 0, f"{i_pos_cells} records")
    cons = qr["conservation"]
    cres = max(abs(x) for x in cons["charge_residual_rel"])
    checks.add("charge_conservation", cres < 1e-6, f"max relative residual {cres:.2e}")
    checks.add("energy_conservation", abs(cons["energy_residual_rel"]) < 1e-6,
               f"relative residual {cons['energy_residual_rel']:.2e} (losses: bleed {cons['bleed_loss_j']:.4f} J, "
               f"leak {cons['leak_loss_j']:.4f} J, R17 {cons['charge_resistor_loss_j']:.4f} J, "
               f"R21 {cons['discharge_load_loss_j']:.4f} J, series {cons['series_loss_j']:.4f} J)")
    a = anchors({k: v["value"] for k, v in man["parameters"].items()})
    same = all(abs(_flat(a[k]) - _flat(man["hand_check_anchors"][k])) < 1e-9 for k in a)
    checks.add("physics_anchors_recomputed_from_parameters", same,
               f"C_eq={a['c_equivalent_f']:.4f}F tau_bleed={a['tau_bleed_s'][0]:.1f}s "
               f"tau_charge={a['tau_charge_s']:.2f}s I0_charge={a['i_charge_initial_a']:.4f}A")

    # ---- events: causality and label consistency
    checks.add("event_causality", *_causality(read_jsonl(ev_path)))
    checks.add("labels_only_from_applied", *_labels_vs_events(read_jsonl(ev_path), read_jsonl(tr_path)))
    heat_applied = any(e["event_type"] == "APPLIED" and e["fault_type"] == "HEAT" for e in read_jsonl(ev_path))
    checks.add("heat_only_in_simulation_only_domain",
               (not heat_applied) or (man["scenario_domain"] != "hardware_compatible_model"
                                      and not man["hardware_operable"]), f"heat_applied={heat_applied}")
    ev_bad = sum(1 for e in read_jsonl(ev_path) if e["physical_fault_verified"] or e["source"] != "synthetic")
    checks.add("events_physical_fault_verified_false", ev_bad == 0, f"{ev_bad} events")
    mism = qr.get("expectation_mismatches", [])
    checks.add("scenario_expectations", not mism, f"{mism[:3]}", warn=True)

    # ---- UART log
    uart = run_dir / "nano_uart.log"
    if uart.exists():
        checks.add("uart_log_frames", *_uart_check(uart, read_jsonl(ev_path)))
    else:
        checks.add("uart_log_frames", None, "no nano_uart.log (generated without --emit-uart)")
    return {"run_id": man["run_id"], "scenario_id": man["scenario_id"], "checks": checks.items}


def _flat(x):
    return x[0] if isinstance(x, list) else x


def _causality(events) -> tuple[bool, str]:
    state: dict = {}
    problems = []
    for e in events:
        if e["fault_type"] not in ("ESR", "LEAK", "HEAT"):
            continue
        key = (e["fault_type"], e["cell_id"])
        st = state.setdefault(key, {"req": None, "cmd": None, "app": None})
        t, et = e["t_sim_s"], e["event_type"]
        if et == "REQUESTED" and e["requested_value"]:
            st["req"] = t
        elif et == "COMMANDED" and e["commanded_value"]:
            if st["req"] is None or st["req"] > t:
                problems.append(f"{key} COMMANDED without prior REQUESTED at {t}")
            st["cmd"] = t
        elif et == "APPLIED":
            if st["cmd"] is None or st["cmd"] > t:
                problems.append(f"{key} APPLIED without prior COMMANDED at {t}")
            st["app"] = t
        elif et == "OBSERVABLE":
            if st["app"] is None or st["app"] > t:
                problems.append(f"{key} OBSERVABLE before APPLIED at {t}")
        elif et == "RELEASED":
            if st["app"] is None or st["app"] > t:
                problems.append(f"{key} RELEASED without APPLIED at {t}")
            st["app"] = None
            st["cmd"] = None
    return not problems, ("REQUESTED<=COMMANDED<=APPLIED<=OBSERVABLE, RELEASED after APPLIED" if not problems
                          else "; ".join(problems[:5]))


def _labels_vs_events(events, truth) -> tuple[bool, str]:
    intervals: dict = {}
    for e in events:
        if e["fault_type"] in ("ESR", "LEAK", "HEAT") and e["event_type"] in ("APPLIED", "RELEASED"):
            key = (e["fault_type"], e["cell_id"])
            lst = intervals.setdefault(key, [])
            if e["event_type"] == "APPLIED":
                if not lst or lst[-1][1] is not None:
                    lst.append([e["t_sim_s"], None])
            elif lst and lst[-1][1] is None:
                lst[-1][1] = e["t_sim_s"]
    bad = 0
    n = 0
    for t in truth:
        n += 1
        for kind, mask in (("ESR", t["target_esr_mask"]), ("LEAK", t["target_leak_mask"]), ("HEAT", t["target_heat_mask"])):
            for cell in range(1, 5):
                on = bool(mask & (1 << (cell - 1)))
                inside = any(a <= t["t_sim_s"] and (b is None or t["t_sim_s"] < b)
                             for a, b in intervals.get((kind, cell), []))
                if on != inside:
                    bad += 1
    return bad == 0, f"{n} truth records, {bad} label/event mismatches"


def _uart_check(path: Path, events) -> tuple[bool, str]:
    windows = []
    open_t = None
    for e in events:
        if e["fault_type"] == "UART" and e["event_type"] == "APPLIED":
            open_t = e["t_sim_s"] if open_t is None else open_t
        if e["fault_type"] == "UART" and e["event_type"] == "RELEASED" and open_t is not None:
            windows.append((open_t, e["t_sim_s"]))
            open_t = None
    if open_t is not None:
        windows.append((open_t, math.inf))
    n = crc_out = crc_in = too_long = fmt = 0
    kinds: dict = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            ts, direction, frame = line.rstrip("\n").split(" ", 2)
            t = float(ts)
            n += 1
            if len(frame) + 1 > P.MAX_FRAME:
                too_long += 1
            try:
                f = P.decode_payload(P.parse_line(frame))
                kinds[f.kind] = kinds.get(f.kind, 0) + 1
            except P.ProtocolError as e:
                in_win = any(a <= t <= b + 0.5 for a, b in windows)
                if e.kind == "CRC" and in_win:
                    crc_in += 1
                elif e.kind == "CRC":
                    crc_out += 1
                else:
                    fmt += 1
    ok = crc_out == 0 and too_long == 0 and fmt == 0
    return ok, (f"{n} frames {dict(sorted(kinds.items()))}; CRC errors inside fault windows {crc_in}, outside "
                f"{crc_out}; >192B {too_long}; format errors {fmt}")


def validate_dataset(path: Path) -> dict:
    runs = find_runs(path)
    results = [validate_run(r) for r in runs]
    n_fail = sum(1 for r in results for c in r["checks"] if c["status"] == "FAIL")
    n_warn = sum(1 for r in results for c in r["checks"] if c["status"] == "WARN")
    return {"schema_version": "cg_sim_validation_v1", "path": str(path), "runs": len(results),
            "status": "PASS" if (results and n_fail == 0) else "FAIL", "failed_checks": n_fail,
            "warnings": n_warn, "results": results,
            "notice": "synthetic validation only - not measured validation, not a hardware authorization"}


# --------------------------------------------------------------------------- physics self-checks
def physics_checks(dt: float = 0.02) -> dict:
    """Hand-check anchors, dt-halving convergence and conservation on short runs."""
    from .scenario import expand_runs
    from .scheduler import simulate
    from .electrical import Plant
    from .parameters import default_table

    pv = {k: p.value for k, p in default_table().items()}
    ideal = dict(pv, basic_esr_ohm=[0.0] * 4, shunt_resistance_ohm=0.0)
    a = anchors(ideal)
    out = {"anchors_ideal": a}
    # dt halving on a charge + ESR + leak scenario
    base = {"schema_version": "cg_sim_config_v1", "seed": 7, "physics_dt_s": dt, "scenarios": [
        {"id": "N-04_dt_check", "duration_s": 60, "initial_voltage_v": [0.3, 0.32, 0.31, 0.3],
         "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True},
                     {"t_s": 5, "type": "ESR", "cell_id": 2, "enable": True},
                     {"t_s": 10, "type": "LEAK", "cell_id": 3, "enable": True},
                     {"t_s": 40, "type": "CHARGE", "enable": False}]}]}
    def pair(d0: float) -> tuple[dict, dict]:
        res = {}
        for label, d in (("dt", d0), ("dt_half", d0 / 2)):
            cfg = copy.deepcopy(base)
            cfg["physics_dt_s"] = d
            res[label] = simulate(expand_runs(cfg)[0])
        tr1, tr2 = res["dt"].truth_w.records, res["dt_half"].truth_w.records
        on1 = [(e["event_type"], e["t_sim_s"]) for e in res["dt"].events_w.records if e["event_type"] != "OBSERVABLE"]
        on2 = [(e["event_type"], e["t_sim_s"]) for e in res["dt_half"].events_w.records
               if e["event_type"] != "OBSERVABLE"]
        return res, {
            "dt": d0,
            "max_abs_dv_v": max(abs(x - y) for r1, r2 in zip(tr1, tr2)
                                for x, y in zip(r1["v_cap_internal_v"], r2["v_cap_internal_v"])),
            "max_abs_di_a": max(abs(r1["i_pack_true_a"] - r2["i_pack_true_a"]) for r1, r2 in zip(tr1, tr2)),
            "final_state_max_abs_dv_v_unrounded": max(abs(a - b) for a, b in zip(res["dt"].plant.v,
                                                                                res["dt_half"].plant.v)),
            "final_temp_max_abs_dT_c_unrounded": max(abs(a - b) for a, b in zip(res["dt"].plant.temps,
                                                                               res["dt_half"].plant.temps)),
            "event_times_identical": on1 == on2, "tolerance_v": 1e-6, "tolerance_a": 1e-6}
    res, out["dt_halving"] = pair(dt)
    _, out["dt_halving_coarse"] = pair(0.2)
    out["conservation"] = res["dt"].qr["conservation"]
    # bleed time constant from the integrator
    p = Plant(dict(pv, initial_voltage_v=[1.2] * 4))
    p.advance(5000.0, 0.5)
    out["bleed_check"] = {"v_after_tau_v": p.v[0], "expected_v": 1.2 * math.exp(-1.0)}
    return out


SENS_SCENARIOS = {
    "N-02_time_to_charge_stop_s": {"id": "N-02_s", "duration_s": 200, "initial_voltage_v": [0.3] * 4,
                                   "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True}]},
    "N-03_time_to_discharge_stop_s": {"id": "N-03_s", "duration_s": 60, "initial_voltage_v": [1.2] * 4,
                                      "actions": [{"t_s": 0, "type": "ARM"},
                                                  {"t_s": 1, "type": "DISCHARGE", "enable": True}]},
    "N-01_cell1_v_after_600s_v": {"id": "N-01_s", "duration_s": 600, "initial_voltage_v": [1.2] * 4, "actions": []},
    "F-04_cell4_peak_temp_c": {"id": "F-04_s", "duration_s": 300, "scenario_domain": "simulation_only",
                               "initial_voltage_v": [1.2] * 4,
                               "simulation_override": {"virtual_heater_safety_model_enabled": True,
                                                       "sensor_revision": "revised_divider_2p5v"},
                               "actions": [{"t_s": 0, "type": "ARM"},
                                           {"t_s": 5, "type": "HEAT", "cell_id": 4, "pwm": 128}]},
}
SENS_VARIATIONS = {
    "baseline": {}, "C x0.9": {"capacitance_f": 4.5}, "C x1.1": {"capacitance_f": 5.5},
    "basic_esr x0.5": {"basic_esr_ohm": 0.025}, "basic_esr x2": {"basic_esr_ohm": 0.1},
    "R2 x0.95": {"bleed_resistance_ohm": 950.0}, "R2 x1.05": {"bleed_resistance_ohm": 1050.0},
    "R_th x0.7": {"thermal_resistance_k_per_w": 35.0}, "R_th x1.3": {"thermal_resistance_k_per_w": 65.0},
    "C_th x0.7": {"thermal_capacitance_j_per_k": 4.2}, "C_th x1.3": {"thermal_capacitance_j_per_k": 7.8},
    "R17 netlist 10R": {"charge_resistor_variant": "netlist_10ohm"},
}


def sensitivity() -> dict:
    """One-factor-at-a-time sensitivity of headline quantities (model uncertainty band)."""
    from .scenario import expand_runs
    from .scheduler import simulate
    table = {}
    for vname, overrides in SENS_VARIATIONS.items():
        row = {}
        for metric, sc in SENS_SCENARIOS.items():
            s = copy.deepcopy(sc)
            s["params"] = dict(overrides)
            cfg = {"schema_version": "cg_sim_config_v1", "seed": 11, "physics_dt_s": 0.05,
                   "sensor": {"simulate_sensor_noise": False}, "scenarios": [s]}
            eng = simulate(expand_runs(cfg)[0])
            ev = eng.events_w.records
            if metric.startswith("N-02"):
                stops = [e["t_sim_s"] for e in ev if e["evidence"].get("cge", {}).get("cge_code") == "CHARGE_STOP"]
                row[metric] = round(stops[0] - 1.0, 2) if stops else None
            elif metric.startswith("N-03"):
                stops = [e["t_sim_s"] for e in ev if e["evidence"].get("cge", {}).get("cge_code") == "DISCHARGE_STOP"]
                row[metric] = round(stops[0] - 1.0, 2) if stops else None
            elif metric.startswith("N-01"):
                row[metric] = round(eng.truth_w.records[-1]["v_cap_internal_v"][0], 5)
            else:
                row[metric] = round(max(r["cell_temp_true_c"][3] for r in eng.truth_w.records), 2)
        table[vname] = row
    return {"method": "one-factor-at-a-time, noise off", "results": table}
