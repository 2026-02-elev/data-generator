# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Tap ADC, NTC divider/saturation and INA219 models (spec 4.2-4.4 / 11.2)."""
import numpy as np
import pytest
from conftest import default_pv, run_scenario

from cg_sim.controller import Gates, VirtualNano
from cg_sim.sensors import (TQ_SAT_OPEN, TQ_SHORT_LOW, TQ_VALID, Ina219Model, NanoAdcFrontEnd, classify_temp,
                            ntc_adc_input_v, ntc_resistance, ntc_saturation_temperature_c, ntc_tempout_v,
                            raw_to_tap_v, raw_to_temp_c, tap_adc_input_v, tap_raw_ideal, tap_saturation_voltage)
from cg_sim.state import I2cFaultState, SensorFaultState


def test_tap_divider_5v_gives_2p389v_and_saturates_near_5p23v():
    assert tap_adc_input_v(5.0) == pytest.approx(2.3889, abs=1e-4)
    assert tap_raw_ideal(5.0) == 978                      # 2.3889 V / 2.5 V * 1023 = 977.5
    assert tap_saturation_voltage() == pytest.approx(5.2326, abs=1e-3)
    assert tap_raw_ideal(5.24) == 1023
    assert tap_raw_ideal(5.20) < 1023
    lsb = raw_to_tap_v(1) - raw_to_tap_v(0)
    assert lsb == pytest.approx(2.5 / 1023 * 90 / 43, rel=1e-12)
    assert lsb == pytest.approx(0.00511, abs=1e-5)


def test_cells_are_differences_of_taps_and_noise_is_correlated_through_taps():
    pv = default_pv(adc_noise_counts=2.0)
    fe = NanoAdcFrontEnd(pv, np.random.default_rng(1))
    nano = VirtualNano(pv, Gates())
    faults = SensorFaultState()
    cells, taps = [], []
    for _ in range(3000):
        s = fe.sample([1.0, 2.0, 3.0, 4.0], [22.0] * 4, 5.0, faults)
        m = nano._process_adc(0, s)
        cells.append(m["cells_v"])
        taps.append(m["taps"])
    cells, taps = np.array(cells), np.array(taps)
    assert np.allclose(cells[:, 1], np.round((taps[:, 1] - taps[:, 0]) * 1000) / 1000, atol=1e-9)
    cov = np.cov(cells.T)
    var_tap0 = np.var(taps[:, 0], ddof=1)
    # adjacent cells share tap0 with opposite sign -> negative covariance ~ -var(tap0)
    assert cov[0, 1] < 0
    assert cov[0, 1] == pytest.approx(-var_tap0, rel=0.25)
    assert cov[0, 2] == pytest.approx(0.0, abs=0.2 * var_tap0)


def test_ntc_25c_is_2p5v_and_cold_or_open_both_saturate():
    assert ntc_resistance(25.0) == pytest.approx(10000.0)
    assert ntc_tempout_v(25.0) == pytest.approx(2.5)
    sat_t = ntc_saturation_temperature_c()
    assert 25.0 < sat_t < 25.3
    raw_cold = min(1023, round(ntc_tempout_v(22.0) / 2.5 * 1023))
    raw_open = min(1023, round(ntc_tempout_v(22.0, fault="OPEN") / 2.5 * 1023))
    assert raw_cold == raw_open == 1023
    for raw in (raw_cold, raw_open):
        assert classify_temp(raw, raw_to_temp_c(raw), False, False) == TQ_SAT_OPEN
    assert ntc_tempout_v(22.0, fault="SHORT") == 0.0
    assert classify_temp(0, raw_to_temp_c(0), False, False) == TQ_SHORT_LOW


def test_warm_ntc_is_valid_and_inverts():
    for t in (30.0, 45.0, 60.0, 80.0):
        raw = round(ntc_tempout_v(t) / 2.5 * 1023)
        tc = raw_to_temp_c(raw)
        assert classify_temp(raw, tc, False, False) == TQ_VALID
        assert tc == pytest.approx(t, abs=0.3)


def test_revised_virtual_sensor_distinguishes_cold_from_open():
    rev = "revised_divider_2p5v"
    raw_cold = round(ntc_adc_input_v(ntc_tempout_v(10.0), rev) / 2.5 * 1023)
    raw_open = min(1023, round(ntc_adc_input_v(ntc_tempout_v(10.0, fault="OPEN"), rev) / 2.5 * 1023))
    assert raw_cold < 1020 and raw_open == 1023
    assert raw_to_temp_c(raw_cold, revision=rev) == pytest.approx(10.0, abs=0.3)


def test_cold_vs_open_identical_observation_different_truth():
    eng = run_scenario({"id": "S-02_t", "duration_s": 20, "initial_voltage_v": [1.2] * 4,
                        "actions": [{"t_s": 5, "type": "SENSOR_FAULT", "cell_id": 3, "sensor": "NTC",
                                     "fault": "OPEN"}]})
    obs = {round(r["t_sim_s"]): r for r in eng.obs_inner.records}
    tr = {round(r["t_sim_s"]): r for r in eng.truth_w.records}
    for t in (3, 15):
        assert obs[t]["temperature_quality"][2] == "SATURATED_OR_OPEN"
        assert obs[t]["cell_temperature_c"][2] is None
    assert tr[3]["target_sensor_fault_cell_mask"] == 0
    assert tr[15]["target_sensor_fault_cell_mask"] == 0b0100
    assert tr[15]["cell_temp_true_c"][2] == pytest.approx(22.0, abs=0.01)


def test_ina219_absent_is_null_not_zero():
    ina = Ina219Model(default_pv(ina219_present=False), np.random.default_rng(0))
    assert ina.read(0.2, I2cFaultState()) == (None, "INA219_UNAVAILABLE")
    real = Ina219Model(default_pv(simulate_sensor_noise=False), np.random.default_rng(0))
    assert real.read(0.0, I2cFaultState()) == (0.0, "VALID")          # a real, measured 0 A
    assert real.read(0.1, I2cFaultState(offline=True)) == (None, "I2C_ERROR")
    assert real.read(5.0, I2cFaultState())[1] == "OUT_OF_RANGE"
    eng = run_scenario({"id": "C-03_t", "duration_s": 10, "params": {"ina219_present": False},
                        "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True}]})
    for r in eng.obs_inner.records:
        assert r["pack_current_a"] is None and r["current_quality"] == "INA219_UNAVAILABLE"
    assert any(abs(t["i_pack_true_a"]) > 0.1 for t in eng.truth_w.records)   # truth keeps the real current


def test_ina219_sign_correction_in_normalization_only():
    eng = run_scenario({"id": "N-02_s", "duration_s": 6, "initial_voltage_v": [0.3] * 4,
                        "params": {"ina219_install_sign": -1, "ina219_sign_correction": -1},
                        "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True}]})
    cur = [r["pack_current_a"] for r in eng.obs_inner.records if r["current_quality"] == "VALID"]
    assert max(cur) > 0.1                      # charge is positive after normalization
    assert all(t["i_pack_true_a"] >= 0 for t in eng.truth_w.records)


def test_adc_stuck_and_aref_quality_flags():
    pv = default_pv(simulate_sensor_noise=False)
    fe = NanoAdcFrontEnd(pv, np.random.default_rng(0))
    nano = VirtualNano(pv, Gates())
    f = SensorFaultState()
    f.adc_stuck[3] = 1023
    m = nano._process_adc(0, fe.sample([1, 2, 3, 4], [22] * 4, 5.0, f))
    assert m["vq"] & 1 and m["cells_mv"][3] == -32768 and m["raw"][3] == 1023
    fe.aref_actual = 1.0
    m = nano._process_adc(0, fe.sample([1, 2, 3, 4], [22] * 4, 5.0, SensorFaultState()))
    assert m["vq"] & 4 and all(c == -32768 for c in m["cells_mv"])
    fe.aref_actual = 2.5
    f2 = SensorFaultState()
    f2.adc_stuck[1] = 100
    m = nano._process_adc(0, fe.sample([1, 2, 3, 4], [22] * 4, 5.0, f2))
    assert m["vq"] & 2 and not m["vq"] & 4  # tap inversion flagged, raw kept
    assert m["cells_mv"][1] < 0            # negative difference reported, not clamped
