# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Physical / sensor / controller parameters with units and provenance.

Every parameter carries ``value``, ``unit``, ``source_level`` and
``source_note`` (spec section 0.3).  ``CALIBRATED`` may only be used together
with a calibration run id, the SHA-256 of the measured source data and a
calibration report reference; anything else is refused.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

SOURCE_LEVELS = ("NETLIST", "INTENT", "DATASHEET", "MODEL_ASSUMPTION", "CALIBRATED")


class ParameterError(ValueError):
    """Raised for invalid parameter values or provenance claims."""


@dataclass(frozen=True)
class Param:
    name: str
    value: Any
    unit: str
    source_level: str
    source_note: str
    group: str = "model"
    per_cell: bool = False
    calibration_run_id: str | None = None
    calibration_data_sha256: str | None = None
    calibration_report: str | None = None

    def __post_init__(self) -> None:
        if self.source_level not in SOURCE_LEVELS:
            raise ParameterError(f"{self.name}: unknown source_level {self.source_level!r}")
        if self.source_level == "CALIBRATED":
            missing = [k for k in ("calibration_run_id", "calibration_data_sha256", "calibration_report")
                       if not getattr(self, k)]
            if missing:
                raise ParameterError(
                    f"{self.name}: source_level CALIBRATED requires {', '.join(missing)} "
                    "(measured data hash + calibration report); refusing to label it CALIBRATED")
            h = self.calibration_data_sha256 or ""
            if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
                raise ParameterError(f"{self.name}: calibration_data_sha256 must be a hex SHA-256 digest")

    def to_dict(self) -> dict:
        d = {"value": self.value, "unit": self.unit, "source_level": self.source_level,
             "source_note": self.source_note}
        if self.calibration_run_id:
            d["calibration_run_id"] = self.calibration_run_id
            d["calibration_data_sha256"] = self.calibration_data_sha256
            d["calibration_report"] = self.calibration_report
        return d


N, I, D, M = "NETLIST", "INTENT", "DATASHEET", "MODEL_ASSUMPTION"

# (group, name, default, unit, level, note, per_cell)
_DEFAULTS: list[tuple] = [
    # ---- pack ---------------------------------------------------------
    ("pack", "capacitance_f", [5.0] * 4, "F", I,
     "Ordered DRL 2.7V 5F part (INTENT); PCB1 netlist text says 4.7F (see capacitance_netlist_f). Not measured.", True),
    ("pack", "capacitance_netlist_f", 4.7, "F", N, "PCB1 netlist U1 value text '4.7F' (reference only)", False),
    ("pack", "initial_voltage_v", [0.3] * 4, "V", M, "Initial internal capacitor voltage (scenario choice)", True),
    ("pack", "initial_temperature_c", [22.0] * 4, "degC", M, "Initial cell surface temperature", True),
    ("pack", "cell_rated_v", 2.7, "V", D, "Per-cell maximum rating; NOT a charge target", False),
    # ---- electrical model ----------------------------------------------
    ("model", "v_supply_v", 5.0, "V", I, "+5V_Cell from MP1584 U6; output not yet measured", False),
    ("model", "charge_resistor_variant", "intent_22ohm", "-", I,
     "intent_22ohm (planned R17=22R 5W) or netlist_10ohm (PCB2 netlist R17_1=10R)", False),
    ("model", "charge_resistance_ohm", 22.0, "ohm", I, "R17_1 planned 22R 5W; netlist says 10R; unverified", False),
    ("model", "discharge_resistance_ohm", 10.0, "ohm", N, "R21_1 10R 10W discharge load", False),
    ("model", "bleed_resistance_ohm", [1000.0] * 4, "ohm", N, "R2 1k permanently across each U1", True),
    ("model", "leakage_fault_resistance_ohm", [220.0] * 4, "ohm", N, "R3 220R switched by PC817 (U2)", True),
    ("model", "injected_esr_ohm", [0.47] * 4, "ohm", N, "R1 0.47R 1W inserted/bypassed by RLY1", True),
    ("model", "basic_esr_ohm", [0.05] * 4, "ohm", M, "Cell own ESR + leads; unknown initial guess", True),
    ("model", "internal_leak_resistance_ohm", None, "ohm", M,
     "Supercap self-leakage; None = disabled (not double counted with R2)", False),
    ("model", "wire_resistance_ohm", 0.0, "ohm", M, "Harness/trace resistance; ignored by default", False),
    ("model", "relay_contact_resistance_ohm", 0.0, "ohm", M, "RLY2 contact resistance; ignored by default", False),
    ("model", "shunt_resistance_ohm", 0.1, "ohm", M, "External INA219 shunt (typical R100 breakout); module not in BOM", False),
    ("model", "mos_resistance_ohm", 0.0, "ohm", M, "Q3/Q4 Rds(on); ignored by default", False),
    ("model", "heater_resistance_ohm", 47.0, "ohm", N, "R5 47R 2W heater fed from +5V_Cell (not from the cell)", False),
    ("model", "h4_power_path_closed", True, "-", M, "External INA219 VIN+/VIN- inserted in H4 power path", False),
    ("model", "opto_model", "ideal", "-", M, "ideal (g_opto scaling) or ctr_limited (LED current x CTR limit)", False),
    ("model", "g_opto", [1.0] * 4, "-", M, "PC817 effective conduction 0..1; 1 = IDEAL UPPER BOUND, uncalibrated", True),
    ("model", "opto_vce_sat_v", 0.0, "V", M, "Phototransistor saturation voltage (ideal 0)", False),
    ("model", "opto_ctr", 0.5, "-", D, "PC817C CTR lower bound (only used by ctr_limited)", False),
    ("model", "opto_led_current_a", 0.0115, "A", M, "(5V-1.2V)/R4 330R approximate LED current", False),
    # ---- switching -----------------------------------------------------
    ("switching", "pack_relay_delay_s", 0.010, "s", M, "RLY2 operate/release delay", False),
    ("switching", "esr_relay_delay_s", 0.010, "s", M, "RLY1 operate/release delay", False),
    ("switching", "opto_delay_s", 0.0, "s", M, "PC817 switching delay", False),
    ("switching", "mos_delay_s", 0.0, "s", M, "Q3/Q4 switching delay", False),
    ("switching", "heater_command_lag_s", 0.0, "s", M, "Heater PWM command lag", False),
    ("switching", "esr_relay_stuck", ["none"] * 4, "-", M, "none | open | closed (virtual relay failure)", True),
    ("switching", "opto_fail_open", [False] * 4, "-", M, "Virtual PC817 never conducts", True),
    # ---- thermal -------------------------------------------------------
    ("thermal", "ambient_c", 22.0, "degC", M, "Ambient temperature", False),
    ("thermal", "thermal_capacitance_j_per_k", [6.0] * 4, "J/K", M, "Cell + board lumped heat capacity (guess)", True),
    ("thermal", "thermal_resistance_k_per_w", [50.0] * 4, "K/W", M, "Cell-to-ambient thermal resistance (guess)", True),
    ("thermal", "heater_coupling_eta", [0.8] * 4, "-", M, "Fraction of R5 heat reaching the cell node", True),
    ("thermal", "cell_coupling_w_per_k", 0.01, "W/K", M, "Adjacent cell thermal coupling", False),
    ("thermal", "ntc_lag_s", 10.0, "s", M, "NTC node first-order lag vs cell node", False),
    ("thermal", "esr_resistor_heat_fraction", 0.1, "-", M, "Fraction of R1 dissipation reaching the cell node", False),
    ("thermal", "self_heating_enabled", True, "-", M, "Include I^2*R_esr self heating", False),
    # ---- sensors -------------------------------------------------------
    ("sensor", "aref_v", 2.5, "V", D, "REF3025 nominal 2.5V used by firmware conversion", False),
    ("sensor", "aref_actual_v", 2.5, "V", M, "True reference output in the virtual rig", False),
    ("sensor", "tap_top_ohm", [47000.0] * 4, "ohm", N, "R10/R9/R12/R11 47k tap->ADC", True),
    ("sensor", "tap_bottom_ohm", [43000.0] * 4, "ohm", N, "R24/R27/R26/R25 43k ADC->GND", True),
    ("sensor", "tap_gain_error", [0.0] * 4, "-", M, "Per-channel gain error (fraction)", True),
    ("sensor", "tap_offset_v", [0.0] * 4, "V", M, "Per-channel offset referred to tap voltage", True),
    ("sensor", "adc_bits", 10, "bit", D, "ATmega328P 10-bit ADC", False),
    ("sensor", "adc_noise_counts", 0.5, "LSB", M, "Gaussian noise sigma per conversion", False),
    ("sensor", "adc_oversample", 4, "-", I, "Firmware averages 4 conversions per channel per 5Hz sample", False),
    ("sensor", "bandgap_v", 1.1, "V", D, "ATmega328P internal bandgap (AREF health indicator)", False),
    ("sensor", "ntc_r25_ohm", 10000.0, "ohm", D, "MF52A103F3950 R25", False),
    ("sensor", "ntc_beta_k", 3950.0, "K", D, "MF52A103F3950 beta", False),
    ("sensor", "ntc_pullup_ohm", 10000.0, "ohm", N, "R7 10k from +5V_Cell", False),
    ("sensor", "sensor_revision", "original_direct_2p5v_aref", "-", N,
     "original_direct_2p5v_aref (as built: saturates <= ~25C) or revised_divider_2p5v (virtual only)", False),
    ("sensor", "revised_divider_ratio", 0.5, "-", M, "Only for sensor_revision=revised_divider_2p5v", False),
    ("sensor", "simulate_sensor_noise", True, "-", M, "False sets all sensor noise to zero", False),
    ("sensor", "ina219_present", True, "-", M, "External INA219 on Pi I2C (module not in BOM)", False),
    ("sensor", "ina219_noise_a", 0.0005, "A", M, "INA219 reading noise sigma", False),
    ("sensor", "ina219_lsb_a", 0.0001, "A", D, "Current LSB for 0.1R shunt calibration", False),
    ("sensor", "ina219_gain_error", 0.0, "-", M, "Shunt / calibration gain error", False),
    ("sensor", "ina219_offset_a", 0.0, "A", M, "Offset", False),
    ("sensor", "ina219_range_a", 3.2, "A", D, "PGA /8 with 0.1R shunt", False),
    ("sensor", "ina219_install_sign", 1, "-", M, "+1: shunt orientation reads charge as positive", False),
    ("sensor", "ina219_sign_correction", 1, "-", M, "Sign applied by the normalisation layer", False),
    ("sensor", "ina219_poll_period_s", 0.2, "s", M, "Pi I2C polling period", False),
    ("sensor", "ina219_poll_phase_s", 0.15, "s", M, "Pi I2C polling phase", False),
    ("sensor", "ina219_max_age_s", 0.5, "s", M, "Older INA219 samples are not joined (MISSING)", False),
    # ---- controller (virtual Nano) -------------------------------------
    ("controller", "normal_stop_pack_v", 4.80, "V", I, "Normal charge stop, no auto restart", False),
    ("controller", "normal_stop_cell_v", 1.60, "V", I, "Normal per-cell charge stop", False),
    ("controller", "trip_pack_v", 5.05, "V", I, "Pack OV software trip latch", False),
    ("controller", "trip_cell_v", 1.70, "V", I, "Cell OV software trip latch", False),
    ("controller", "discharge_stop_cell_v", 0.35, "V", I, "Discharge stop", False),
    ("controller", "heat_soft_off_c", 52.0, "degC", I, "Heater soft stop (VALID temperature only)", False),
    ("controller", "trip_temp_c", 60.0, "degC", I, "Over-temperature trip (VALID temperature only)", False),
    ("controller", "rearm_temp_c", 45.0, "degC", I, "RESET allowed only below this (VALID temps)", False),
    ("controller", "heartbeat_timeout_s", 5.0, "s", I, "Heartbeat timeout in ARMED/ACTIVE", False),
    ("controller", "deadtime_s", 0.2, "s", I, "Charge<->discharge dead time (firmware safety_states.md 3)", False),
    ("controller", "relay_settle_s", 0.05, "s", I, "Relay ON -> 50ms -> MOS ON; MOS OFF -> 50ms -> relay OFF", False),
    ("controller", "max_charge_s", 900.0, "s", I, "Charge timeout (firmware)", False),
    ("controller", "max_discharge_s", 900.0, "s", I, "Discharge timeout (firmware)", False),
    ("controller", "max_esr_s", 600.0, "s", I, "ESR injection maximum duration per cell (firmware)", False),
    ("controller", "max_leak_s", 1800.0, "s", I, "LEAK injection maximum duration per cell (firmware)", False),
    ("controller", "max_heat_s", 300.0, "s", I, "HEAT maximum duration; PWM changes do not extend it", False),
    ("controller", "max_esr_concurrent", 4, "-", I, "Simultaneous ESR channels (firmware: no extra limit)", False),
    ("controller", "max_leak_concurrent", 2, "-", I, "Simultaneous LEAK cells (firmware)", False),
    ("controller", "max_heat_concurrent", 1, "-", I, "Simultaneous heaters (firmware)", False),
    ("controller", "heater_max_pwm", 128, "-", I, "PWM upper limit (firmware); larger -> ERR,CONCURRENCY", False),
    ("controller", "self_test_samples", 3, "-", I, "5 Hz samples checked by the power-on self test (POST)", False),
    ("controller", "self_test_max_spread_raw", 10, "LSB", I, "POST: max tap/bandgap raw spread at rest", False),
    ("controller", "stale_trip_s", 0.6, "s", I, "ARMED/ACTIVE sample gap > this -> TRIP STALE_SAMPLE", False),
    ("controller", "charge_noresp_pack_v", 1.0, "V", I, "CHARGE_NO_RESPONSE armed only if pack < this at MOS on", False),
    ("controller", "charge_noresp_window_s", 3.0, "s", I, "CHARGE_NO_RESPONSE observation window", False),
    ("controller", "charge_noresp_min_rise_v", 0.1, "V", I, "Required pack rise within the window", False),
    ("controller", "tap_step_drop_v", 0.3, "V", I, "TAP_STEP: any tap falling more than this in 200 ms while charging", False),
    ("controller", "adc_saturation_raw", 1020, "LSB", I, "raw >= this is saturated (protocol 5.1)", False),
    ("controller", "tap_inversion_margin_v", 0.05, "V", I, "tap[i] < tap[i-1] - margin => TAP_INVERSION", False),
    ("controller", "ntc_short_raw", 5, "LSB", I, "raw <= this is SHORT_OR_LOW", False),
    ("controller", "bandgap_valid_min", 380, "LSB", I, "Bandgap raw window lower bound", False),
    ("controller", "bandgap_valid_max", 540, "LSB", I, "Bandgap raw window upper bound", False),
    ("controller", "pack_near_zero_v", 0.05, "V", I, "PACK_NEAR_ZERO warning threshold", False),
    ("controller", "stale_periods", 2, "-", I, "Missing samples before STALE", False),
    ("controller", "telemetry_seq_start", 0, "-", M, "Initial CGT seq (set near 65535 to exercise wrap)", False),
    # ---- transport / host ----------------------------------------------
    ("transport", "uart_baud", 115200, "baud", I, "115200 8N1", False),
    ("transport", "uart_latency_jitter_s", 0.002, "s", M, "Pi-side receive scheduling jitter (uniform 0..x)", False),
    ("transport", "nano_clock_ppm", 0.0, "ppm", M, "Nano millis() clock error", False),
    ("transport", "boot_delay_s", 0.5, "s", M, "Nano reboot time (outputs off)", False),
    ("host", "host_ping_period_s", 1.0, "s", I, "Pi PING period while ARMED", False),
    ("host", "host_poll_raw", True, "-", M, "Pi requests RAW after each CGT to fill nano_adc_*_raw", False),
    ("host", "host_resync_on_reconnect", True, "-", I, "Pi sends SYNC after link restore / Nano BOOT", False),
    ("host", "time_guard_s", 0.005, "s", M, "INA219 sample must be at least this older than the Nano sample", False),
]

GROUPS = ("pack", "model", "switching", "thermal", "sensor", "controller", "transport", "host")

# Accepted aliases (illustrative example YAML of the requirements package)
ALIASES = {"basic_esr_ohm_assumed": "basic_esr_ohm"}
NOTE_KEYS = {"unspecified_parameter_note", "note", "notes"}
# keys handled outside the parameter table but allowed inside sections
SECTION_SPECIAL = {
    "pack": {"cells"},
    "controller": {"virtual_model_mapping_assumed", "virtual_heater_safety_model_enabled"},
    "sensor": {"ntc_original_direct_to_2p5v_aref"},
}

# Parameters that may change during a run through the PARAM action
DYNAMIC_PARAMS = {"ambient_c", "v_supply_v", "aref_actual_v"}


def default_table() -> dict[str, Param]:
    table = {}
    for group, name, value, unit, level, note, per_cell in _DEFAULTS:
        table[name] = Param(name=name, value=copy.deepcopy(value), unit=unit, source_level=level,
                            source_note=note, group=group, per_cell=per_cell)
    return table


class ParamSet:
    """Mutable-by-copy collection of :class:`Param` with override bookkeeping."""

    def __init__(self, table: dict[str, Param] | None = None):
        self.table: dict[str, Param] = table if table is not None else default_table()

    def copy(self) -> "ParamSet":
        return ParamSet(dict(self.table))

    def __contains__(self, name: str) -> bool:
        return name in self.table

    def v(self, name: str) -> Any:
        return self.table[name].value

    def values(self) -> dict[str, Any]:
        return {k: copy.deepcopy(p.value) for k, p in self.table.items()}

    def to_dict(self) -> dict:
        return {k: p.to_dict() for k, p in sorted(self.table.items())}

    def override(self, name: str, spec: Any, note: str = "config override") -> None:
        name = ALIASES.get(name, name)
        if name not in self.table:
            raise ParameterError(f"unknown parameter {name!r}")
        old = self.table[name]
        level, src_note, cal = None, None, {}
        value = spec
        if isinstance(spec, dict) and "value" in spec:
            unknown = set(spec) - {"value", "source_level", "source_note", "calibration_run_id",
                                   "calibration_data_sha256", "calibration_report", "unit"}
            if unknown:
                raise ParameterError(f"{name}: unknown provenance keys {sorted(unknown)}")
            if "unit" in spec and spec["unit"] != old.unit:
                raise ParameterError(f"{name}: unit {spec['unit']!r} != {old.unit!r}")
            value = spec["value"]
            level = spec.get("source_level")
            src_note = spec.get("source_note")
            cal = {k: spec.get(k) for k in ("calibration_run_id", "calibration_data_sha256", "calibration_report")}
        value = _coerce(old, value)
        if level is None:
            level = old.source_level if _same(value, old.value) else "MODEL_ASSUMPTION"
        if src_note is None:
            src_note = old.source_note if _same(value, old.value) else f"{note} (default {old.value!r} [{old.source_level}])"
        self.table[name] = Param(name=name, value=value, unit=old.unit, source_level=level, source_note=src_note,
                                 group=old.group, per_cell=old.per_cell, **cal)

    def set_with_level(self, name: str, value: Any, level: str, note: str) -> None:
        old = self.table[name]
        self.table[name] = Param(name=name, value=_coerce(old, value), unit=old.unit, source_level=level,
                                 source_note=note, group=old.group, per_cell=old.per_cell)


def _same(a: Any, b: Any) -> bool:
    return a == b


def _coerce(old: Param, value: Any) -> Any:
    """Broadcast scalars for per-cell params, validate types and finiteness."""
    if old.per_cell:
        if not isinstance(value, (list, tuple)):
            value = [value] * 4
        if len(value) != 4:
            raise ParameterError(f"{old.name}: expected 4 values (one per cell), got {len(value)}")
        return [_coerce_scalar(old, x) for x in value]
    return _coerce_scalar(old, value)


def _coerce_scalar(old: Param, x: Any) -> Any:
    ref = old.value[0] if isinstance(old.value, list) else old.value
    if old.name == "internal_leak_resistance_ohm":
        if x is None:
            return None
        ref = 1.0
    if isinstance(ref, bool):
        if not isinstance(x, bool):
            raise ParameterError(f"{old.name}: expected boolean, got {x!r}")
        return x
    if isinstance(ref, (int, float)):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ParameterError(f"{old.name}: expected number, got {x!r}")
        if isinstance(x, float) and not math.isfinite(x):
            raise ParameterError(f"{old.name}: non-finite value")
        return int(x) if isinstance(ref, int) and float(x).is_integer() else float(x) if isinstance(ref, float) else x
    if isinstance(ref, str):
        if not isinstance(x, str):
            raise ParameterError(f"{old.name}: expected string, got {x!r}")
        return x
    return x


ENUMS = {
    "charge_resistor_variant": {"intent_22ohm", "netlist_10ohm"},
    "opto_model": {"ideal", "ctr_limited"},
    "sensor_revision": {"original_direct_2p5v_aref", "revised_divider_2p5v"},
}


def validate_values(ps: ParamSet) -> list[str]:
    """Range checks. Returns a list of error strings (empty when valid)."""
    errs = []
    for name, allowed in ENUMS.items():
        if ps.v(name) not in allowed:
            errs.append(f"{name}: {ps.v(name)!r} not in {sorted(allowed)}")
    for s in ps.v("esr_relay_stuck"):
        if s not in ("none", "open", "closed"):
            errs.append(f"esr_relay_stuck: {s!r} not in none/open/closed")
    positive = ["capacitance_f", "bleed_resistance_ohm", "leakage_fault_resistance_ohm", "charge_resistance_ohm",
                "discharge_resistance_ohm", "heater_resistance_ohm", "thermal_capacitance_j_per_k",
                "thermal_resistance_k_per_w", "tap_top_ohm", "tap_bottom_ohm", "ntc_r25_ohm", "ntc_beta_k",
                "ntc_pullup_ohm", "aref_v", "uart_baud", "ina219_poll_period_s", "ina219_lsb_a"]
    for n in positive:
        vals = ps.v(n) if isinstance(ps.v(n), list) else [ps.v(n)]
        if any(x <= 0 for x in vals):
            errs.append(f"{n}: must be > 0")
    nonneg = ["injected_esr_ohm", "basic_esr_ohm", "wire_resistance_ohm", "relay_contact_resistance_ohm",
              "shunt_resistance_ohm", "mos_resistance_ohm", "adc_noise_counts", "ina219_noise_a",
              "pack_relay_delay_s", "esr_relay_delay_s", "opto_delay_s", "mos_delay_s", "heater_command_lag_s",
              "ntc_lag_s", "uart_latency_jitter_s", "deadtime_s", "relay_settle_s", "boot_delay_s",
              "initial_voltage_v", "aref_actual_v"]
    for n in nonneg:
        vals = ps.v(n) if isinstance(ps.v(n), list) else [ps.v(n)]
        if any(x < 0 for x in vals):
            errs.append(f"{n}: must be >= 0")
    for n in ("g_opto", "heater_coupling_eta", "esr_resistor_heat_fraction"):
        vals = ps.v(n) if isinstance(ps.v(n), list) else [ps.v(n)]
        if any(x < 0 or x > 1 for x in vals):
            errs.append(f"{n}: must be within [0, 1]")
    if ps.v("ina219_install_sign") not in (1, -1) or ps.v("ina219_sign_correction") not in (1, -1):
        errs.append("ina219 signs must be +1 or -1")
    if not 0 <= ps.v("telemetry_seq_start") <= 65535:
        errs.append("telemetry_seq_start must be 0..65535")
    if not 0 < ps.v("heater_max_pwm") <= 255:
        errs.append("heater_max_pwm must be 1..255")
    return errs


def apply_charge_variant(ps: ParamSet) -> None:
    """Resolve the R17 variant: netlist_10ohm forces 10R with NETLIST provenance."""
    if ps.v("charge_resistor_variant") == "netlist_10ohm":
        ps.set_with_level("charge_resistance_ohm", 10.0, "NETLIST",
                          "PCB2 netlist R17_1 = 10R design variant (planned assembly is 22R)")


# Normal operating limits; exceeding them is only allowed in simulation_only_boundary scenarios.
NORMAL_LIMITS = {
    "normal_stop_pack_v": ("max", 4.80), "normal_stop_cell_v": ("max", 1.60),
    "trip_pack_v": ("max", 5.05), "trip_cell_v": ("max", 1.70),
    "discharge_stop_cell_v": ("min", 0.35), "heat_soft_off_c": ("max", 52.0), "trip_temp_c": ("max", 60.0),
    "heartbeat_timeout_s": ("max", 5.0), "v_supply_v": ("max", 5.25),
}


def limit_violations(ps: ParamSet) -> list[str]:
    out = []
    for name, (kind, lim) in NORMAL_LIMITS.items():
        v = ps.v(name)
        if (kind == "max" and v > lim + 1e-12) or (kind == "min" and v < lim - 1e-12):
            out.append(f"{name}={v} exceeds normal limit {lim}")
    iv = ps.v("initial_voltage_v")
    if max(iv) > ps.table["normal_stop_cell_v"].value + 1e-12 or max(iv) > 1.60 + 1e-12:
        out.append(f"initial_voltage_v {iv} above normal per-cell limit 1.60V")
    if sum(iv) > 4.80 + 1e-12:
        out.append(f"initial pack voltage {sum(iv):.3f}V above normal limit 4.80V")
    return out


@dataclass
class Resolved:
    """Plain-float snapshot of the parameters used inside the hot loops."""
    values: dict = field(default_factory=dict)

    def __getattr__(self, item):
        try:
            return self.__dict__["values"][item]
        except KeyError as exc:
            raise AttributeError(item) from exc
