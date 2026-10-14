# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Electrical model hand-check anchors (spec 3.5 / 11.1) and integrator checks."""
import math

import pytest
from conftest import default_pv, ideal_pv, run_scenario

from cg_sim.electrical import Plant, anchors, equivalent_capacitance
from cg_sim.thermal import heater_power_w
from cg_sim.validation import physics_checks


def closed_plant(pv, charge=False, discharge=False, esr=None, leak=None, heat=None):
    p = Plant(pv)
    a = p.applied
    a.pack_relay = charge or discharge
    a.charge_mos, a.discharge_mos = charge, discharge
    for i in esr or []:
        a.esr_inserted[i - 1] = True
    for i in leak or []:
        a.leak_conducting[i - 1] = True
    for i, pwm in (heat or {}).items():
        a.heater_pwm[i - 1] = pwm
    p.refresh_inputs()
    return p


def test_equivalent_capacitance_4x5F():
    assert equivalent_capacitance([5.0] * 4) == pytest.approx(1.25)
    assert anchors(default_pv())["c_equivalent_f"] == pytest.approx(1.25)


def test_bleed_time_constant_5000s():
    a = anchors(default_pv())
    assert a["tau_bleed_s"] == [pytest.approx(5000.0)] * 4
    p = Plant(default_pv(initial_voltage_v=[1.2] * 4))
    p.advance(5000.0, 0.5)
    for v in p.v:
        assert v == pytest.approx(1.2 * math.exp(-1.0), rel=1e-6)


def test_charge_anchor_22ohm_initial_current_power_and_tau():
    a = anchors(ideal_pv())
    assert a["tau_charge_s"] == pytest.approx(27.5)
    assert a["i_charge_initial_a"] == pytest.approx(0.2273, abs=1e-4)
    assert a["p_charge_resistor_initial_w"] == pytest.approx(1.136, abs=1e-3)
    p = closed_plant(ideal_pv(initial_voltage_v=[0.0] * 4), charge=True)
    assert p.series_current() == pytest.approx(5.0 / 22.0)
    assert p.snapshot()["p_charge_resistor_w"] == pytest.approx(25.0 / 22.0)
    # analytic RC with the R2 bleed: C_eq dV/dt = (5-V)/22 - V/4000
    g = 1 / 22 + 1 / 4000
    vinf, tau = 5 * (1 / 22) / g, 1.25 / g
    p.advance(27.5, 0.02)
    assert sum(p.v) == pytest.approx(vinf * (1 - math.exp(-27.5 / tau)), rel=1e-7)


def test_discharge_anchor_4v8_10ohm():
    a = anchors(ideal_pv())
    assert a["i_discharge_at_4v8_a"] == pytest.approx(-0.48)
    assert a["p_discharge_at_4v8_w"] == pytest.approx(2.304)
    p = closed_plant(ideal_pv(initial_voltage_v=[1.2] * 4), discharge=True)
    assert p.series_current() == pytest.approx(-0.48)
    assert p.snapshot()["p_discharge_resistor_w"] == pytest.approx(2.304)


def test_sign_convention_charge_positive_discharge_negative():
    assert closed_plant(default_pv(initial_voltage_v=[0.5] * 4), charge=True).series_current() > 0
    assert closed_plant(default_pv(initial_voltage_v=[0.5] * 4), discharge=True).series_current() < 0


def test_relay_or_h4_open_means_zero_series_current_but_bleed_continues():
    p = closed_plant(default_pv(initial_voltage_v=[1.0] * 4), charge=True)
    p.applied.pack_relay = False
    p.refresh_inputs()
    assert p.series_current() == 0.0
    v0 = p.v[0]
    p.advance(10, 0.02)
    assert p.v[0] < v0                     # R2 bleed still discharges
    q = closed_plant(default_pv(initial_voltage_v=[1.0] * 4, h4_power_path_closed=False), discharge=True)
    assert q.series_current() == 0.0


def test_heater_is_not_an_electrical_load():
    assert heater_power_w(255, 5.0, 47.0) == pytest.approx(25 / 47, abs=1e-12)
    assert heater_power_w(255, 5.0, 47.0) == pytest.approx(0.532, abs=1e-3)
    pv = default_pv(initial_voltage_v=[1.2] * 4)
    a, b = closed_plant(pv), closed_plant(pv, heat={1: 255, 2: 255, 3: 255, 4: 255})
    assert b.series_current() == 0.0
    a.advance(100, 0.05)
    b.advance(100, 0.05)
    assert a.v == b.v                       # identical electrical trajectory
    assert b.temps[0] > a.temps[0] + 1.0    # but the cell warms
    assert b.conservation()["heater_energy_from_5v_j"] == pytest.approx(4 * 0.5319 * 100, rel=1e-3)


def test_esr_drop_only_at_taps_and_only_with_current():
    pv = ideal_pv(initial_voltage_v=[1.2] * 4)
    p = closed_plant(pv, discharge=True, esr=[2])
    i = p.series_current()
    assert i == pytest.approx(-4.8 / 10.47)
    snap = p.snapshot()
    cell2_terminal = snap["v_tap_terminal_v"][1] - snap["v_tap_terminal_v"][0]
    assert cell2_terminal - snap["v_cap_internal_v"][1] == pytest.approx(i * 0.47)
    assert snap["v_tap_terminal_v"][0] == pytest.approx(snap["v_cap_internal_v"][0])   # cell 1 unaffected
    rest = closed_plant(pv, esr=[2])                                                      # I = 0
    s2 = rest.snapshot()
    assert s2["v_tap_terminal_v"][1] - s2["v_tap_terminal_v"][0] == pytest.approx(s2["v_cap_internal_v"][1])


def test_leak_adds_220ohm_path_while_r2_bleed_remains():
    p = closed_plant(default_pv(initial_voltage_v=[1.2] * 4), leak=[1])
    s = p.snapshot()
    assert s["i_bleed_a"] == [pytest.approx(1.2e-3)] * 4
    assert s["i_leak_extra_a"][0] == pytest.approx(1.2 / 220, rel=1e-9)
    assert s["i_leak_extra_a"][0] == pytest.approx(5.45e-3, abs=1e-5)
    assert s["i_leak_extra_a"][1:] == [0.0, 0.0, 0.0]
    g = closed_plant(default_pv(initial_voltage_v=[1.2] * 4, g_opto=[0.5] * 4), leak=[1]).snapshot()
    assert g["i_leak_extra_a"][0] == pytest.approx(0.5 * 1.2 / 220)


def test_series_esr_adds_for_multiple_cells():
    pv = ideal_pv(initial_voltage_v=[1.0] * 4)
    assert closed_plant(pv, discharge=True, esr=[1, 3]).r_series == pytest.approx(0.94)
    assert closed_plant(pv, discharge=True, esr=[1, 2, 3, 4]).r_series == pytest.approx(1.88)


def test_cell_voltage_never_negative_and_energy_includes_clamp():
    p = closed_plant(default_pv(initial_voltage_v=[0.02, 1.0, 1.0, 1.0]), discharge=True)
    p.advance(30, 0.02)
    assert min(p.v) >= 0.0
    c = p.conservation()
    assert c["clamp_events"] > 0
    assert abs(c["energy_residual_rel"]) < 1e-9


def test_conservation_in_full_run():
    eng = run_scenario({"id": "N-04_cons", "duration_s": 60, "initial_voltage_v": [0.3] * 4,
                        "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True},
                                    {"t_s": 5, "type": "LEAK", "cell_id": 2, "enable": True},
                                    {"t_s": 10, "type": "ESR", "cell_id": 1, "enable": True},
                                    {"t_s": 30, "type": "CHARGE", "enable": False},
                                    {"t_s": 32, "type": "DISCHARGE", "enable": True}]})
    c = eng.qr["conservation"]
    assert max(abs(x) for x in c["charge_residual_rel"]) < 1e-9
    assert abs(c["energy_residual_rel"]) < 1e-9
    assert c["simultaneous_charge_discharge_s"] == 0.0
    assert c["supply_energy_j"] > 0 and c["discharge_load_loss_j"] > 0 and c["leak_loss_j"] > 0


def test_dt_halving_converges_and_event_times_identical():
    res = physics_checks(dt=0.02)
    d = res["dt_halving"]
    assert d["max_abs_dv_v"] < 1e-6
    assert d["max_abs_di_a"] < 1e-6
    assert d["final_state_max_abs_dv_v_unrounded"] < 1e-9
    assert d["event_times_identical"]
    assert res["bleed_check"]["v_after_tau_v"] == pytest.approx(res["bleed_check"]["expected_v"], rel=1e-6)


def test_netlist_10ohm_variant_selectable():
    from cg_sim.scenario import expand_runs
    from conftest import base_cfg
    cfg = base_cfg(model={"charge_resistor_variant": "netlist_10ohm"})
    cfg["scenarios"] = [{"id": "N-02_v", "duration_s": 5, "actions": []}]
    run = expand_runs(cfg)[0]
    assert run.pv["charge_resistance_ohm"] == 10.0
    assert run.params.table["charge_resistance_ohm"].source_level == "NETLIST"
    assert anchors(dict(run.pv, basic_esr_ohm=[0] * 4, shunt_resistance_ohm=0))["i_charge_initial_a"] == pytest.approx(0.5)
