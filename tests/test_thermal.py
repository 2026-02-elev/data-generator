# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Thermal model, heater locking and NTC observation of heating (spec 4.1 / 5.2)."""
import math

import pytest
from conftest import cge_codes, default_pv, run_scenario

from cg_sim.electrical import Plant
from cg_sim.thermal import heater_power_w, steady_state_rise_k, time_constant_s

HEAT_SIM = {"scenario_domain": "simulation_only", "hardware_operable": False,
            "simulation_override": {"virtual_heater_safety_model_enabled": True,
                                    "sensor_revision": "revised_divider_2p5v"}}


def test_heater_power_scales_with_pwm_duty():
    assert heater_power_w(0, 5.0, 47.0) == 0.0
    assert heater_power_w(255, 5.0, 47.0) == pytest.approx(0.5319, abs=1e-4)
    assert heater_power_w(128, 5.0, 47.0) == pytest.approx(0.5319 * 128 / 255, abs=1e-4)
    with pytest.raises(ValueError):
        heater_power_w(256, 5.0, 47.0)


def test_isolated_cell_first_order_response():
    pv = default_pv(cell_coupling_w_per_k=0.0, ntc_lag_s=0.0, self_heating_enabled=False)
    p = Plant(pv)
    p.applied.heater_pwm[0] = 255
    p.refresh_inputs()
    tau = time_constant_s(6.0, 50.0)
    rise = steady_state_rise_k(255, 5.0, 47.0, 0.8, 50.0)
    assert rise == pytest.approx(0.8 * 0.5319 * 50, rel=1e-3)
    p.advance(tau, 0.1)
    assert p.temps[0] - 22.0 == pytest.approx(rise * (1 - math.exp(-1)), rel=1e-6)
    assert p.temps[1] == pytest.approx(22.0)            # no coupling -> neighbour unchanged


def test_ntc_node_lags_cell_temperature_and_coupling_heats_neighbours():
    p = Plant(default_pv())
    p.applied.heater_pwm[1] = 255
    p.refresh_inputs()
    p.advance(30, 0.1)
    assert p.ntc_temps[1] < p.temps[1]
    assert p.temps[0] > 22.0 and p.temps[2] > 22.0     # adjacent coupling


def test_heat_locked_by_default_hardware_locked():
    eng = run_scenario({"id": "F-04_lock", "duration_s": 8, "scenario_domain": "simulation_only",
                        "hardware_operable": False,
                        "actions": [{"t_s": 0, "type": "ARM"},
                                    {"t_s": 2, "type": "HEAT", "cell_id": 1, "pwm": 100, "expect": "REJECTED"}]})
    rej = [e for e in eng.events_w.records if e["event_type"] == "FAULT_REJECTED"]
    assert rej and rej[0]["evidence"]["cga"].endswith("ERR,HARDWARE_LOCKED")
    assert all(r["target_heat_mask"] == 0 for r in eng.truth_w.records)


def test_heat_refused_when_original_ntc_saturated_temp_invalid():
    eng = run_scenario({"id": "F-04_ti", "duration_s": 8, "scenario_domain": "simulation_only",
                        "hardware_operable": False,
                        "simulation_override": {"virtual_heater_safety_model_enabled": True},
                        "actions": [{"t_s": 0, "type": "ARM"},
                                    {"t_s": 2, "type": "HEAT", "cell_id": 4, "pwm": 100, "expect": "REJECTED"}]})
    rej = [e for e in eng.events_w.records if e["event_type"] == "FAULT_REJECTED"]
    assert rej[0]["evidence"]["cga"].endswith("ERR,TEMP_INVALID")


def test_simulation_only_heat_raises_valid_ntc_and_soft_stop_at_52c():
    sc = dict(HEAT_SIM, id="F-04_soft", duration_s=120, initial_voltage_v=[1.0] * 4,
              params={"thermal_capacitance_j_per_k": 0.3, "thermal_resistance_k_per_w": 300.0,
                      "cell_coupling_w_per_k": 0.001},
              actions=[{"t_s": 0, "type": "ARM"}, {"t_s": 5, "type": "HEAT", "cell_id": 2, "pwm": 128}])
    eng = run_scenario(sc)
    stops = [c for c in cge_codes(eng) if c[1] == "HEAT_STOP"]
    assert stops and stops[0][2] == "TEMP_SOFT_LIMIT"
    obs_at_stop = [r for r in eng.obs_inner.records if r["t_sim_s"] <= stops[0][0]][-1]
    assert obs_at_stop["temperature_quality"][1] == "VALID"
    assert 48.0 < obs_at_stop["cell_temperature_c"][1] < 52.0
    assert not eng.qr["counts"]["trips"]                  # soft stop prevented the 60 C trip
    ev = {e["event_type"] for e in eng.events_w.records if e["fault_type"] == "HEAT"}
    assert {"REQUESTED", "COMMANDED", "APPLIED", "OBSERVABLE", "RELEASED"} <= ev


def test_over_temperature_trip_for_valid_hot_cell():
    sc = dict(HEAT_SIM, id="F-04_trip", duration_s=10, initial_voltage_v=[1.0] * 4,
              initial_temperature_c=[61.0, 22.0, 22.0, 22.0], actions=[])
    eng = run_scenario(sc)
    assert eng.qr["counts"]["trips"][0]["trip"] == "OVER_TEMP"
