# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Scenario DSL: YAML loading, strict validation, run expansion and seeding.

Validation is strict: unknown keys / action types, out-of-range cell ids,
times beyond the scenario duration, heater use without the explicit
simulation-only override and attempts to exceed normal operating limits outside
``simulation_only_boundary`` are all errors.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import GENERATOR_VERSION
from .parameters import (DYNAMIC_PARAMS, GROUPS, NOTE_KEYS, SECTION_SPECIAL, ALIASES, ParameterError, ParamSet,
                         apply_charge_variant, default_table, limit_violations, validate_values)

CONFIG_SCHEMA_VERSION = "cg_sim_config_v1"
DOMAINS = ("hardware_compatible_model", "simulation_only", "simulation_only_boundary")

FAMILIES = {
    "N-01": ("normal", "rest self-discharge through R2"), "N-02": ("normal", "normal charge to stop"),
    "N-03": ("normal", "normal discharge to 0.35V"), "N-04": ("normal", "charge-rest-discharge-rest"),
    "N-05": ("normal", "repeated normal sessions"), "F-01": ("ESR", "single cell ESR"),
    "F-02": ("ESR", "multi cell ESR"), "F-03": ("LEAK", "220R leakage"), "F-04": ("HEAT", "heater (sim only)"),
    "F-05": ("multi_fault", "combined faults"), "F-06": ("normal", "parameter variation, not a fault label"),
    "S-01": ("sensor_fault", "ADC saturation / AREF / sample drop"), "S-02": ("sensor_fault", "NTC cold vs open"),
    "S-03": ("sensor_fault", "NTC short / ADC stuck / noise"), "C-01": ("transport_fault", "UART CRC/loss/dup/wrap"),
    "C-02": ("transport_fault", "heartbeat loss / reconnect"), "C-03": ("i2c_fault", "INA219 offline/delay/shunt"),
    "L-01": ("boundary", "simulation-only limit boundary"),
}
REQUIRED_FAMILIES = tuple(FAMILIES)

TOP_KEYS = {"schema_version", "seed", "fixed_epoch_utc", "physics_dt_s", "sample_period_s", "telemetry_period_s",
            "truth_period_s", "runtime", "dataset", "assumptions", "scenarios", "description", "param_sampling",
            *GROUPS}
RUNTIME_KEYS = {"enable_real_uart", "emit_uart_log", "physical_harness_verified", "physical_fault_verified",
                "virtual_model_mapping_assumed"}
DATASET_KEYS = {"device_id", "pack_id", "split_fractions", "deployment_prevalence", "label_transition_window_s"}
SCENARIO_KEYS = {"id", "family", "description", "duration_s", "scenario_domain", "hardware_operable",
                 "simulation_only", "initial_voltage_v", "initial_temperature_c", "params", "param_sampling", "repeats",
                 "simulation_override", "actions", "tags", "split"}
OVERRIDE_KEYS = {"virtual_heater_safety_model_enabled", "sensor_revision"}
REPEAT_KEYS = {"count", "initial_voltage_jitter_v", "initial_temperature_jitter_c", "same_cell_set"}
SPLITS = ("in_distribution", "held_out_fault_intensity", "held_out_sensor_shift", "held_out_boundary")

COMMON_ACTION_KEYS = {"t_s", "type", "expect", "note"}
ACTION_KEYS = {
    "ARM": set(), "OFF": set(), "TRIP": set(), "RESET": set(), "SYNC": set(),
    "MCU_RESET": {"reason"},
    "CHARGE": {"enable", "duration_s"}, "DISCHARGE": {"enable", "duration_s"},
    "ESR": {"cell_id", "enable", "duration_s"}, "LEAK": {"cell_id", "enable", "duration_s"},
    "HEAT": {"cell_id", "pwm", "duration_s"},
    "SENSOR_FAULT": {"sensor", "fault", "cell_id", "raw", "sigma_mult", "duration_s"},
    "AREF_FAULT": {"aref_v", "fault", "duration_s"},
    "UART_FAULT": {"fault", "probability", "direction", "duration_s"},
    "I2C_FAULT": {"fault", "probability", "delay_s", "gain_error", "duration_s"},
    "PARAM": {"name", "value"},
}
SENSOR_FAULTS = {"NTC": {"OPEN", "SHORT", "STUCK", "NOISE", "CLEAR"}, "TAP": {"OPEN", "STUCK", "NOISE", "CLEAR"},
                 "ADC": {"SAMPLE_DROP", "CLEAR"}, "HARNESS": {"DISCONNECT", "CLEAR"}}
UART_FAULTS = {"CRC_CORRUPT", "DROP", "DUPLICATE", "DISCONNECT", "HOST_SILENT", "CLEAR"}
I2C_FAULTS = {"OFFLINE", "ERROR", "DELAY", "SHUNT_ERROR", "CLEAR"}
MCU_RESET_REASONS = {"WATCHDOG", "BROWNOUT", "POWER_ON", "EXTERNAL"}


class ConfigError(ValueError):
    """Raised with a list of human readable problems."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid configuration:\n  - " + "\n  - ".join(errors))


# --------------------------------------------------------------------------- hashing / seeding
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive_seed(*parts: Any) -> int:
    """Stable 63-bit seed from arbitrary parts (independent of generation order)."""
    h = hashlib.sha256("|".join(str(p) for p in ("cg_sim",) + parts).encode()).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def rng_for(run_seed: int, stream: str) -> np.random.Generator:
    return np.random.default_rng(derive_seed(run_seed, stream))


# --------------------------------------------------------------------------- loading
class _StrictBoolLoader(yaml.SafeLoader):
    """SafeLoader where only true/false are booleans (YAML 1.1 would turn OFF/ON/yes/no into bools)."""


_StrictBoolLoader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:bool"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
for _ch in "tTfF":
    _StrictBoolLoader.yaml_implicit_resolvers.setdefault(_ch, []).append(
        ("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")))


def load_yaml_text(text: str):
    return yaml.load(text, Loader=_StrictBoolLoader)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.load(fh, Loader=_StrictBoolLoader)
    if not isinstance(cfg, dict):
        raise ConfigError([f"{path}: top level must be a mapping"])
    return cfg


@dataclass
class RunSpec:
    run_id: str
    scenario_id: str
    family: str
    class_label: str
    repeat_index: int
    description: str
    duration_s: float
    domain: str
    hardware_operable: bool
    actions: list
    params: ParamSet
    pv: dict
    run_seed: int
    master_seed: int
    param_group: str
    sampled_params: dict
    config_hash: str
    dataset_config_hash: str
    physics_dt_s: float
    sample_period_s: float
    telemetry_period_s: float
    truth_period_s: float
    fixed_epoch_utc: str
    device_id: str
    pack_id: str
    virtual_model_mapping_assumed: bool
    heater_override: bool
    emit_uart: bool
    split: str
    tags: list
    label_window_s: float
    split_fractions: dict = field(default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15})
    deployment_normal_share: float = 0.95
    scenario_raw: dict = field(default_factory=dict)
    assumptions: list = field(default_factory=list)


# --------------------------------------------------------------------------- validation helpers
def _num(errs, where, v, lo=None, hi=None, integer=False, allow_none=False):
    if v is None and allow_none:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not float(v).is_integer()):
        errs.append(f"{where}: expected {'integer' if integer else 'number'}, got {v!r}")
        return
    if lo is not None and v < lo:
        errs.append(f"{where}: {v} < {lo}")
    if hi is not None and v > hi:
        errs.append(f"{where}: {v} > {hi}")


def _unknown(errs, where, d, allowed):
    if not isinstance(d, dict):
        errs.append(f"{where}: expected a mapping")
        return False
    for k in d:
        if k not in allowed:
            errs.append(f"{where}: unknown key {k!r}")
    return True


def _base_params(cfg: dict, errs: list) -> ParamSet:
    ps = ParamSet(default_table())
    for group in GROUPS:
        sec = cfg.get(group)
        if sec is None:
            continue
        if not isinstance(sec, dict):
            errs.append(f"{group}: expected a mapping")
            continue
        for k, v in sec.items():
            if k in NOTE_KEYS or k in SECTION_SPECIAL.get(group, set()):
                continue
            name = ALIASES.get(k, k)
            if name not in ps.table:
                errs.append(f"{group}.{k}: unknown parameter")
                continue
            try:
                ps.override(name, v)
            except ParameterError as e:
                errs.append(f"{group}.{k}: {e}")
    pk = cfg.get("pack") or {}
    if isinstance(pk, dict) and "cells" in pk and pk["cells"] != 4:
        errs.append("pack.cells: cell_count is fixed to 4")
    sens = cfg.get("sensor") or {}
    if isinstance(sens, dict) and "ntc_original_direct_to_2p5v_aref" in sens:
        if sens["ntc_original_direct_to_2p5v_aref"] is not True:
            errs.append("sensor.ntc_original_direct_to_2p5v_aref: the as-built board is direct; use "
                        "scenario simulation_override.sensor_revision for a virtual revised sensor")
    for k in ("sample_period_s", "telemetry_period_s"):
        pass
    return ps


def _global_flags(cfg: dict, errs: list) -> dict:
    rt = cfg.get("runtime") or {}
    ctl = cfg.get("controller") or {}
    _unknown(errs, "runtime", rt, RUNTIME_KEYS)
    for k in ("enable_real_uart", "physical_harness_verified", "physical_fault_verified"):
        if rt.get(k, False) is not False:
            errs.append(f"runtime.{k} must be false for the synthetic generator "
                        f"({'real serial ports are never driven' if k == 'enable_real_uart' else 'synthetic data are never physically verified'})")
    vm = [d["virtual_model_mapping_assumed"] for d in (rt, ctl) if isinstance(d, dict)
          and "virtual_model_mapping_assumed" in d]
    if len(set(map(bool, vm))) > 1:
        errs.append("virtual_model_mapping_assumed differs between runtime and controller sections")
    heat = ctl.get("virtual_heater_safety_model_enabled", False) if isinstance(ctl, dict) else False
    if not isinstance(heat, bool):
        errs.append("controller.virtual_heater_safety_model_enabled must be boolean")
    return {"virtual_model_mapping_assumed": bool(vm[0]) if vm else True,
            "heater_override": bool(heat), "emit_uart": bool(rt.get("emit_uart_log", True))}


def _validate_sampling(errs, where, spec, ps: ParamSet):
    if spec is None:
        return
    if not isinstance(spec, dict):
        errs.append(f"{where}: expected mapping")
        return
    for name, d in spec.items():
        w = f"{where}.{name}"
        if name not in ps.table:
            errs.append(f"{w}: unknown parameter")
            continue
        if not _unknown(errs, w, d, {"dist", "mean", "sd", "low", "high", "per_cell", "clip"}):
            continue
        dist = d.get("dist")
        if dist not in ("normal", "uniform", "lognormal"):
            errs.append(f"{w}.dist must be normal|uniform|lognormal")
        elif dist == "uniform":
            _num(errs, f"{w}.low", d.get("low"))
            _num(errs, f"{w}.high", d.get("high"))
        else:
            _num(errs, f"{w}.mean", d.get("mean"))
            _num(errs, f"{w}.sd", d.get("sd"), lo=0)
        ref = ps.table[name].value
        if isinstance(ref, list):
            ref = ref[0]
        if isinstance(ref, bool) or not isinstance(ref, (int, float)):
            errs.append(f"{w}: only numeric parameters can be sampled")


def _validate_action(errs, where, a: dict, dur: float, domain: str, heater_ok: bool):
    if not isinstance(a, dict):
        errs.append(f"{where}: action must be a mapping")
        return
    typ = a.get("type")
    if typ not in ACTION_KEYS:
        errs.append(f"{where}: unknown action type {typ!r} (allowed: {', '.join(sorted(ACTION_KEYS))})")
        return
    _unknown(errs, where, a, COMMON_ACTION_KEYS | ACTION_KEYS[typ])
    _num(errs, f"{where}.t_s", a.get("t_s"), lo=0, hi=dur)
    if a.get("expect") not in (None, "ACCEPTED", "REJECTED"):
        errs.append(f"{where}.expect must be ACCEPTED or REJECTED")
    t = a.get("t_s") if isinstance(a.get("t_s"), (int, float)) else 0
    if "duration_s" in a:
        _num(errs, f"{where}.duration_s", a["duration_s"], lo=0)
        if isinstance(a["duration_s"], (int, float)) and t + a["duration_s"] > dur + 1e-9:
            errs.append(f"{where}: t_s + duration_s = {t + a['duration_s']} beyond scenario duration {dur}")
    needs_cell = typ in ("ESR", "LEAK", "HEAT") or (typ == "SENSOR_FAULT" and a.get("sensor") in ("NTC", "TAP"))
    if needs_cell:
        if "cell_id" not in a:
            errs.append(f"{where}: cell_id required")
        else:
            _num(errs, f"{where}.cell_id", a["cell_id"], lo=1, hi=4, integer=True)
    elif "cell_id" in a:
        errs.append(f"{where}: cell_id not applicable to {typ}")
    if typ in ("CHARGE", "DISCHARGE", "ESR", "LEAK"):
        if not isinstance(a.get("enable"), bool):
            errs.append(f"{where}.enable must be true/false")
        if a.get("enable") is False and "duration_s" in a:
            errs.append(f"{where}: duration_s only allowed when enable is true")
    if typ == "HEAT":
        _num(errs, f"{where}.pwm", a.get("pwm"), lo=0, hi=255, integer=True)
        if isinstance(a.get("pwm"), int) and a["pwm"] > 0 and a.get("expect") != "REJECTED":
            if not heater_ok or domain == "hardware_compatible_model":
                errs.append(f"{where}: HEAT is LOCKED; requires scenario_domain simulation_only and "
                            "simulation_override.virtual_heater_safety_model_enabled: true "
                            "(or expect: REJECTED to model the refusal)")
    if typ == "SENSOR_FAULT":
        sensor, fault = a.get("sensor"), a.get("fault")
        if sensor not in SENSOR_FAULTS:
            errs.append(f"{where}.sensor must be one of {sorted(SENSOR_FAULTS)}")
        elif fault not in SENSOR_FAULTS[sensor]:
            errs.append(f"{where}.fault {fault!r} not valid for sensor {sensor} ({sorted(SENSOR_FAULTS[sensor])})")
        if fault == "STUCK":
            _num(errs, f"{where}.raw", a.get("raw"), lo=0, hi=1023, integer=True)
        if fault == "NOISE":
            _num(errs, f"{where}.sigma_mult", a.get("sigma_mult"), lo=0)
    if typ == "AREF_FAULT":
        if a.get("fault") not in (None, "CLEAR"):
            errs.append(f"{where}.fault must be CLEAR (or give aref_v)")
        if a.get("fault") is None:
            _num(errs, f"{where}.aref_v", a.get("aref_v"), lo=0, hi=5.0)
    if typ == "UART_FAULT":
        if a.get("fault") not in UART_FAULTS:
            errs.append(f"{where}.fault must be one of {sorted(UART_FAULTS)}")
        if "probability" in a:
            _num(errs, f"{where}.probability", a["probability"], lo=0, hi=1)
        if a.get("direction") not in (None, "both", "nano_to_pi", "pi_to_nano"):
            errs.append(f"{where}.direction must be both|nano_to_pi|pi_to_nano")
    if typ == "I2C_FAULT":
        if a.get("fault") not in I2C_FAULTS:
            errs.append(f"{where}.fault must be one of {sorted(I2C_FAULTS)}")
        if "probability" in a:
            _num(errs, f"{where}.probability", a["probability"], lo=0, hi=1)
        if a.get("fault") == "DELAY":
            _num(errs, f"{where}.delay_s", a.get("delay_s"), lo=0, hi=60)
        if a.get("fault") == "SHUNT_ERROR":
            _num(errs, f"{where}.gain_error", a.get("gain_error"), lo=-0.5, hi=0.5)
    if typ == "MCU_RESET" and a.get("reason", "WATCHDOG") not in MCU_RESET_REASONS:
        errs.append(f"{where}.reason must be one of {sorted(MCU_RESET_REASONS)}")
    if typ == "PARAM":
        if a.get("name") not in DYNAMIC_PARAMS:
            errs.append(f"{where}.name must be one of {sorted(DYNAMIC_PARAMS)}")
        else:
            _num(errs, f"{where}.value", a.get("value"), lo=0)
            if a["name"] == "v_supply_v" and isinstance(a.get("value"), (int, float)) and a["value"] > 5.25 \
                    and domain != "simulation_only_boundary":
                errs.append(f"{where}: v_supply_v {a['value']} exceeds normal 5.25V; only allowed in "
                            "simulation_only_boundary")


def family_of(sc: dict) -> str | None:
    if "family" in sc:
        return sc["family"]
    m = re.match(r"^([NFSCL]-\d{2})", str(sc.get("id", "")))
    return m.group(1) if m else None


# --------------------------------------------------------------------------- main entry points
def validate_config(cfg: dict) -> list[str]:
    """Return a list of errors (empty = valid)."""
    try:
        expand_runs(cfg)
    except ConfigError as e:
        return e.errors
    return []


def expand_runs(cfg: dict, only: list[str] | None = None) -> list[RunSpec]:
    errs: list[str] = []
    _unknown(errs, "config", cfg, TOP_KEYS)
    if cfg.get("schema_version") != CONFIG_SCHEMA_VERSION:
        errs.append(f"schema_version must be {CONFIG_SCHEMA_VERSION!r}")
    _num(errs, "seed", cfg.get("seed"), lo=0, integer=True)
    epoch = cfg.get("fixed_epoch_utc", "2026-10-14T00:00:00Z")
    try:
        datetime.fromisoformat(str(epoch).replace("Z", "+00:00"))
    except ValueError:
        errs.append(f"fixed_epoch_utc: not RFC3339 {epoch!r}")
    dt = cfg.get("physics_dt_s", 0.02)
    _num(errs, "physics_dt_s", dt, lo=1e-4, hi=0.2)
    sp = cfg.get("sample_period_s", 0.2)
    tp = cfg.get("telemetry_period_s", 1.0)
    trp = cfg.get("truth_period_s", 1.0)
    if sp != 0.2:
        errs.append("sample_period_s: the firmware safety loop is fixed at 0.2 s (5 Hz)")
    if tp != 1.0:
        errs.append("telemetry_period_s: CGT telemetry is fixed at 1.0 s (1 Hz)")
    _num(errs, "truth_period_s", trp, lo=0.2, hi=60)
    if isinstance(trp, (int, float)) and abs(round(trp / 0.2) * 0.2 - trp) > 1e-9:
        errs.append("truth_period_s must be a multiple of 0.2 s")
    flags = _global_flags(cfg, errs)
    base = _base_params(cfg, errs)
    ds = cfg.get("dataset") or {}
    _unknown(errs, "dataset", ds, DATASET_KEYS)
    label_window = ds.get("label_transition_window_s", 1.0) if isinstance(ds, dict) else 1.0
    _num(errs, "dataset.label_transition_window_s", label_window, lo=0, hi=60)
    if isinstance(ds, dict) and "split_fractions" in ds:
        sf = ds["split_fractions"]
        if not isinstance(sf, dict) or set(sf) != {"train", "val", "test"} or abs(sum(sf.values()) - 1) > 1e-6:
            errs.append("dataset.split_fractions must be {train, val, test} summing to 1")
    dep = (ds or {}).get("deployment_prevalence", {"normal": 0.95}) if isinstance(ds, dict) else {"normal": 0.95}
    if not isinstance(dep, dict) or set(dep) != {"normal"} or not 0 < dep.get("normal", 0) < 1:
        errs.append("dataset.deployment_prevalence must be {normal: share in (0,1)}")
        dep = {"normal": 0.95}
    assumptions = cfg.get("assumptions") or []
    if not isinstance(assumptions, list) or not all(isinstance(x, str) for x in assumptions):
        errs.append("assumptions must be a list of strings")
    _validate_sampling(errs, "param_sampling", cfg.get("param_sampling"), base)
    scenarios = cfg.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        errs.append("scenarios: non-empty list required")
        raise ConfigError(errs)
    ids = [s.get("id") if isinstance(s, dict) else None for s in scenarios]
    for d in sorted({i for i in ids if ids.count(i) > 1 and i is not None}):
        errs.append(f"duplicate scenario id {d!r}")
    if only:
        missing = [x for x in only if x not in ids]
        if missing:
            errs.append(f"--scenarios: unknown ids {missing}")
    if errs:
        raise ConfigError(errs)

    master_seed = int(cfg["seed"])
    globals_part = {k: v for k, v in cfg.items() if k != "scenarios"}
    dataset_hash = sha256_text(canonical_json({"config": cfg, "generator_version": GENERATOR_VERSION}))
    runs: list[RunSpec] = []
    for idx, sc in enumerate(scenarios):
        where = f"scenarios[{idx}]"
        if not isinstance(sc, dict):
            errs.append(f"{where}: expected mapping")
            continue
        sid = sc.get("id")
        where = f"scenario {sid!r}"
        _unknown(errs, where, sc, SCENARIO_KEYS)
        if not isinstance(sid, str) or not re.match(r"^[A-Za-z0-9_.-]+$", sid or ""):
            errs.append(f"{where}: id must match [A-Za-z0-9_.-]+")
            continue
        fam = family_of(sc)
        if fam not in FAMILIES:
            errs.append(f"{where}: cannot derive family (id must start with one of {', '.join(FAMILIES)} "
                        "or give 'family')")
            continue
        dur = sc.get("duration_s")
        _num(errs, f"{where}.duration_s", dur, lo=1, hi=8 * 24 * 3600)
        if not isinstance(dur, (int, float)) or isinstance(dur, bool):
            continue
        domain = sc.get("scenario_domain", "simulation_only" if sc.get("simulation_only") else
                        "hardware_compatible_model")
        if domain not in DOMAINS:
            errs.append(f"{where}.scenario_domain must be one of {DOMAINS}")
            continue
        if fam == "L-01" and domain != "simulation_only_boundary":
            errs.append(f"{where}: L-01 must use scenario_domain simulation_only_boundary")
        if sc.get("simulation_only") is True and domain == "hardware_compatible_model":
            errs.append(f"{where}: simulation_only true conflicts with hardware_compatible_model domain")
        hw = sc.get("hardware_operable", domain == "hardware_compatible_model")
        if not isinstance(hw, bool):
            errs.append(f"{where}.hardware_operable must be boolean")
        elif hw and domain != "hardware_compatible_model":
            errs.append(f"{where}: hardware_operable must be false for {domain}")
        ov = sc.get("simulation_override") or {}
        _unknown(errs, f"{where}.simulation_override", ov, OVERRIDE_KEYS)
        heater = bool(ov.get("virtual_heater_safety_model_enabled", flags["heater_override"]))
        if heater and domain == "hardware_compatible_model":
            errs.append(f"{where}: virtual heater override requires scenario_domain simulation_only")
        if "sensor_revision" in ov and domain == "hardware_compatible_model" \
                and ov["sensor_revision"] != "original_direct_2p5v_aref":
            errs.append(f"{where}: a revised (virtual) NTC sensor requires a simulation_only domain")
        split = sc.get("split", "held_out_boundary" if domain == "simulation_only_boundary" else "in_distribution")
        if split not in SPLITS:
            errs.append(f"{where}.split must be one of {SPLITS}")
        tags = sc.get("tags", [])
        if not isinstance(tags, list):
            errs.append(f"{where}.tags must be a list")
        acts = sc.get("actions", [])
        if not isinstance(acts, list):
            errs.append(f"{where}.actions must be a list")
            acts = []
        for j, a in enumerate(acts):
            _validate_action(errs, f"{where}.actions[{j}]", a, float(dur), domain, heater)

        # parameters for this scenario
        ps = base.copy()
        for key, val in (("initial_voltage_v", sc.get("initial_voltage_v")),
                         ("initial_temperature_c", sc.get("initial_temperature_c"))):
            if val is not None:
                try:
                    ps.override(key, val, note=f"scenario {sid}")
                except ParameterError as e:
                    errs.append(f"{where}.{key}: {e}")
        if "sensor_revision" in ov:
            try:
                ps.override("sensor_revision", ov["sensor_revision"], note="simulation_override (virtual sensor)")
            except ParameterError as e:
                errs.append(f"{where}.simulation_override.sensor_revision: {e}")
        params = sc.get("params") or {}
        if not isinstance(params, dict):
            errs.append(f"{where}.params must be a mapping")
            params = {}
        for k, v in params.items():
            try:
                ps.override(k, v, note=f"scenario {sid} override")
            except ParameterError as e:
                errs.append(f"{where}.params.{k}: {e}")
        apply_charge_variant(ps)
        errs.extend(f"{where}: {e}" for e in validate_values(ps))
        if domain != "simulation_only_boundary":
            errs.extend(f"{where}: {e} (only allowed in simulation_only_boundary)" for e in limit_violations(ps))
        if max(ps.v("initial_voltage_v")) > ps.v("cell_rated_v"):
            errs.append(f"{where}: initial voltage above the 2.7V cell rating is never generated")
        sampling = dict(cfg.get("param_sampling") or {})
        sampling.update(sc.get("param_sampling") or {})
        _validate_sampling(errs, f"{where}.param_sampling", sc.get("param_sampling"), ps)
        rep = sc.get("repeats") or {}
        if rep:
            _unknown(errs, f"{where}.repeats", rep, REPEAT_KEYS)
            _num(errs, f"{where}.repeats.count", rep.get("count", 1), lo=1, hi=1000, integer=True)
            for k in ("initial_voltage_jitter_v", "initial_temperature_jitter_c"):
                if k in rep:
                    _num(errs, f"{where}.repeats.{k}", rep[k], lo=0, hi=1)
        if errs:
            continue
        if only and sid not in only:
            continue
        acts_sorted = sorted((dict(a) for a in acts), key=lambda a: float(a["t_s"]))   # stable sort
        for r in range(int(rep.get("count", 1))):
            run_seed = derive_seed(master_seed, sid, r)
            same = bool(rep.get("same_cell_set", True))
            group_seed = derive_seed(master_seed, sid, "cell_set") if same else run_seed
            rps = ps.copy()
            sampled = _sample_params(rps, sampling, rng_for(group_seed, "params"))
            jit_rng = rng_for(run_seed, "initial_conditions")
            jv = float(rep.get("initial_voltage_jitter_v", 0.0))
            jt = float(rep.get("initial_temperature_jitter_c", 0.0))
            if jv > 0 or jt > 0:
                v0 = [max(0.0, x + float(jit_rng.uniform(-jv, jv))) for x in rps.v("initial_voltage_v")]
                t0 = [x + float(jit_rng.uniform(-jt, jt)) for x in rps.v("initial_temperature_c")]
                rps.override("initial_voltage_v", [round(x, 6) for x in v0], note=f"repeat {r} jitter")
                rps.override("initial_temperature_c", [round(x, 6) for x in t0], note=f"repeat {r} jitter")
                sampled["initial_voltage_v"] = rps.v("initial_voltage_v")
                sampled["initial_temperature_c"] = rps.v("initial_temperature_c")
                if domain != "simulation_only_boundary" and limit_violations(rps):
                    errs.append(f"{where}: repeat {r} jitter pushes initial conditions beyond normal limits")
            pv = rps.values()
            cfg_hash = sha256_text(canonical_json({"globals": globals_part, "scenario": sc, "repeat": r,
                                                   "generator_version": GENERATOR_VERSION}))
            runs.append(RunSpec(
                run_id=f"{sid}__r{r:02d}", scenario_id=sid, family=fam, class_label=FAMILIES[fam][0],
                repeat_index=r, description=str(sc.get("description", "")), duration_s=float(dur), domain=domain,
                hardware_operable=bool(hw), actions=copy.deepcopy(acts_sorted), params=rps, pv=pv,
                run_seed=run_seed, master_seed=master_seed, param_group=f"{sid}:g{group_seed & 0xFFFFFFFF:08x}",
                sampled_params=sampled, config_hash=cfg_hash, dataset_config_hash=dataset_hash,
                physics_dt_s=float(dt), sample_period_s=0.2, telemetry_period_s=1.0, truth_period_s=float(trp),
                fixed_epoch_utc=str(epoch), device_id=str((ds or {}).get("device_id", "cg-sim-001")),
                pack_id=str((ds or {}).get("pack_id", "pack-01")),
                virtual_model_mapping_assumed=flags["virtual_model_mapping_assumed"], heater_override=heater,
                emit_uart=flags["emit_uart"], split=split, tags=list(tags), label_window_s=float(label_window),
                split_fractions=dict((ds or {}).get("split_fractions", {"train": 0.7, "val": 0.15, "test": 0.15})),
                deployment_normal_share=float(dep["normal"]),
                scenario_raw=copy.deepcopy(sc), assumptions=list(assumptions)))
    if errs:
        raise ConfigError(errs)
    return runs


def _sample_params(ps: ParamSet, sampling: dict, rng: np.random.Generator) -> dict:
    out = {}
    for name in sorted(sampling):
        d = sampling[name]
        p = ps.table[name]
        per_cell = d.get("per_cell", p.per_cell)
        n = 4 if (p.per_cell and per_cell) else 1
        if d["dist"] == "uniform":
            vals = rng.uniform(d["low"], d["high"], n)
        elif d["dist"] == "normal":
            vals = rng.normal(d["mean"], d["sd"], n)
        else:
            vals = rng.lognormal(np.log(d["mean"]), d["sd"], n)
        if "clip" in d:
            vals = np.clip(vals, d["clip"][0], d["clip"][1])
        vals = [round(float(x), 9) for x in vals]
        value = (vals if n == 4 else [vals[0]] * 4) if p.per_cell else vals[0]
        ps.set_with_level(name, value, "MODEL_ASSUMPTION",
                          f"sampled once per run ({d['dist']}; {json.dumps({k: v for k, v in d.items() if k != 'dist'})})")
        out[name] = value
    return out
