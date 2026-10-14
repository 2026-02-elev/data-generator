# Author: Yongho Ahn <nanhosoft@gmail.com>
"""4-cell series supercapacitor electrical model + RK4 integrator.

Sign convention: positive series current = CHARGE.

Per cell i (spec 3.2):
    I_bleed_i = v_i / R2_i                         (R2 = 1k, always present)
    I_extra_i = leak_i * g_opto_i * v_i / R3_i     (R3 = 220R via PC817)
    I_int_i   = v_i / R_int_i                      (optional, disabled by default)
    C_i dv_i/dt = I_series - I_bleed_i - I_extra_i - I_int_i

Series current through the external path (charge source 5V/R17, discharge
load R21; both through relay RLY2 and the H4 INA219 path) is algebraic:
    R_series = sum(R_esr_base_i + inserted_i * R1_i) + R_wire + R_relay + R_shunt + R_mos
    charge only:    I = max(0, (Vs - sum v) / (Rc + R_series))
    discharge only: I = -(sum v) / (Rd + R_series)
Relay or H4 path open => I = 0 while R2/R3 bleed continues.

Cumulative tap (terminal) voltages include the I*R_esr drop, the internal
capacitor voltages do not.  The heater (R5) is NOT an electrical load on the
cells; it is fed from +5V_Cell and only enters the thermal model.
"""
from __future__ import annotations

import math

from .state import (AppliedState, IE_BL, IE_HEAT, IE_INT, IE_LK, IE_RC, IE_RD, IE_RS, IE_SUP, IQB, IQI, IQIN,
                    IQX, IT, ITN, IV, NSTATE)
from .thermal import heater_power_w, thermal_derivatives


class Plant:
    """Truth plant: electrical + thermal ODE for 4 cells."""

    def __init__(self, pv: dict):
        self.pv = pv
        self.applied = AppliedState()
        self.ambient_c = float(pv["ambient_c"])
        self.v_supply = float(pv["v_supply_v"])
        y = [0.0] * NSTATE
        for i in range(4):
            y[IV + i] = float(pv["initial_voltage_v"][i])
            y[IT + i] = float(pv["initial_temperature_c"][i])
            y[ITN + i] = float(pv["initial_temperature_c"][i])
        self.y = y
        self.y0_cap_energy = self.cap_energy()
        self.v0 = [y[IV + i] for i in range(4)]
        self.clamp_events = 0
        self.clamp_charge = [0.0] * 4
        self.clamp_energy = 0.0
        self.simultaneous_charge_discharge_s = 0.0
        self.refresh_inputs()

    # ------------------------------------------------------------------
    def refresh_inputs(self) -> None:
        """Pre-compute constants for the current applied (virtual hardware) state."""
        pv, a = self.pv, self.applied
        r1 = pv["injected_esr_ohm"]
        self.r_esr = [pv["basic_esr_ohm"][i] + (r1[i] if a.esr_inserted[i] else 0.0) for i in range(4)]
        self.r_series = (sum(self.r_esr) + pv["wire_resistance_ohm"] + pv["relay_contact_resistance_ohm"]
                         + pv["shunt_resistance_ohm"] + pv["mos_resistance_ohm"])
        path = a.pack_relay and pv["h4_power_path_closed"]
        self.gc = (1.0 / pv["charge_resistance_ohm"]) if (path and a.charge_mos) else 0.0
        self.gd = (1.0 / pv["discharge_resistance_ohm"]) if (path and a.discharge_mos) else 0.0
        self.both_on = a.charge_mos and a.discharge_mos
        self.g_leak = []
        for i in range(4):
            on = a.leak_conducting[i]
            self.g_leak.append(pv["g_opto"][i] / pv["leakage_fault_resistance_ohm"][i] if on else 0.0)
        ctr_lim = pv["opto_ctr"] * pv["opto_led_current_a"] if pv["opto_model"] == "ctr_limited" else math.inf
        self.leak_imax = ctr_lim
        self.vce = pv["opto_vce_sat_v"]
        self.g_bleed = [1.0 / r for r in pv["bleed_resistance_ohm"]]
        rint = pv["internal_leak_resistance_ohm"]
        self.g_int = 0.0 if rint is None else 1.0 / rint
        self.p_heater = [heater_power_w(a.heater_pwm[i], self.v_supply, pv["heater_resistance_ohm"]) for i in range(4)]
        frac = pv["esr_resistor_heat_fraction"]
        on = pv["self_heating_enabled"]
        self.self_heat_r = [(pv["basic_esr_ohm"][i] + (r1[i] * frac if a.esr_inserted[i] else 0.0)) if on else 0.0
                            for i in range(4)]
        self.heat_in = [pv["heater_coupling_eta"][i] * self.p_heater[i] for i in range(4)]

    def set_dynamic(self, name: str, value: float) -> None:
        if name == "ambient_c":
            self.ambient_c = float(value)
        elif name == "v_supply_v":
            self.v_supply = float(value)
        self.refresh_inputs()

    # ------------------------------------------------------------------
    def path_currents(self, s: float):
        """Return (I_series, I_supply, I_discharge_load, V_node) for pack sum voltage s."""
        gc, gd = self.gc, self.gd
        g = gc + gd
        if g == 0.0:
            return 0.0, 0.0, 0.0, s
        vth = self.v_supply * gc / g
        i = (vth - s) / (1.0 / g + self.r_series)
        if gd == 0.0 and i < 0.0:          # charge path only: P-MOS path does not source reverse current
            return 0.0, 0.0, 0.0, s
        vn = s + i * self.r_series
        i_sup = gc * (self.v_supply - vn)
        i_dis = gd * vn
        return i, i_sup, i_dis, vn

    def leak_current(self, i: int, v: float) -> float:
        g = self.g_leak[i]
        if g == 0.0:
            return 0.0
        x = g * max(v - self.vce, 0.0)
        return min(x, self.leak_imax)

    def deriv(self, y):
        v = y[0:4]
        s = v[0] + v[1] + v[2] + v[3]
        i, i_sup, i_dis, vn = self.path_currents(s)
        dy = [0.0] * NSTATE
        caps = self.pv["capacitance_f"]
        e_bl = e_lk = e_int = 0.0
        p_in = [0.0] * 4
        i2 = i * i
        for k in range(4):
            vk = v[k]
            ib = vk * self.g_bleed[k]
            ix = self.leak_current(k, vk)
            ii = vk * self.g_int
            dy[IV + k] = (i - ib - ix - ii) / caps[k]
            dy[IQB + k] = ib
            dy[IQX + k] = ix
            dy[IQI + k] = ii
            e_bl += vk * ib
            e_lk += vk * ix
            e_int += vk * ii
            p_in[k] = self.heat_in[k] + i2 * self.self_heat_r[k]
        pv = self.pv
        dT, dTn = thermal_derivatives(y[IT:IT + 4], y[ITN:ITN + 4], self.ambient_c, p_in,
                                      pv["thermal_capacitance_j_per_k"], pv["thermal_resistance_k_per_w"],
                                      pv["cell_coupling_w_per_k"], pv["ntc_lag_s"])
        for k in range(4):
            dy[IT + k] = dT[k]
            dy[ITN + k] = dTn[k]
        dy[IQIN] = i
        dy[IE_SUP] = self.v_supply * i_sup
        dy[IE_RC] = (i_sup * i_sup / self.gc) if self.gc else 0.0
        dy[IE_RD] = i_dis * vn
        dy[IE_RS] = i2 * self.r_series
        dy[IE_BL] = e_bl
        dy[IE_LK] = e_lk
        dy[IE_INT] = e_int
        dy[IE_HEAT] = self.p_heater[0] + self.p_heater[1] + self.p_heater[2] + self.p_heater[3]
        return dy

    def rk4_step(self, h: float) -> None:
        y = self.y
        n = NSTATE
        k1 = self.deriv(y)
        y2 = [y[j] + 0.5 * h * k1[j] for j in range(n)]
        k2 = self.deriv(y2)
        y3 = [y[j] + 0.5 * h * k2[j] for j in range(n)]
        k3 = self.deriv(y3)
        y4 = [y[j] + h * k3[j] for j in range(n)]
        k4 = self.deriv(y4)
        h6 = h / 6.0
        self.y = [y[j] + h6 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]) for j in range(n)]
        caps = self.pv["capacitance_f"]
        for k in range(4):
            if self.y[IV + k] < 0.0:               # v_i never negative (0 boundary)
                vneg = self.y[IV + k]
                self.clamp_events += 1
                self.clamp_charge[k] += -vneg * caps[k]
                self.clamp_energy += 0.5 * caps[k] * vneg * vneg
                self.y[IV + k] = 0.0
        if self.both_on:
            self.simultaneous_charge_discharge_s += h

    def advance(self, duration: float, dt_max: float) -> None:
        if duration <= 0.0:
            return
        n = max(1, math.ceil(duration / dt_max - 1e-9))
        h = duration / n
        for _ in range(n):
            self.rk4_step(h)

    # ------------------------------------------------------------------
    @property
    def v(self) -> list:
        return self.y[IV:IV + 4]

    @property
    def temps(self) -> list:
        return self.y[IT:IT + 4]

    @property
    def ntc_temps(self) -> list:
        return self.y[ITN:ITN + 4]

    def cap_energy(self) -> float:
        caps = self.pv["capacitance_f"]
        return sum(0.5 * caps[k] * self.y[IV + k] ** 2 for k in range(4))

    def series_current(self) -> float:
        return self.path_currents(sum(self.v))[0]

    def tap_voltages(self) -> list:
        """Cumulative terminal tap voltages (A0..A3 inputs before the divider)."""
        i = self.series_current()
        taps, acc = [], 0.0
        for k in range(4):
            acc += self.y[IV + k] + i * self.r_esr[k]
            taps.append(acc)
        return taps

    def snapshot(self) -> dict:
        v = self.v
        s = sum(v)
        i, i_sup, i_dis, vn = self.path_currents(s)
        ib = [v[k] * self.g_bleed[k] for k in range(4)]
        ix = [self.leak_current(k, v[k]) for k in range(4)]
        ii = [v[k] * self.g_int for k in range(4)]
        taps = self.tap_voltages()
        return {
            "v_cap_internal_v": v, "v_tap_terminal_v": taps, "v_pack_terminal_v": taps[3],
            "cell_temp_true_c": self.temps, "ntc_node_temp_true_c": self.ntc_temps,
            "i_pack_true_a": i, "i_bleed_a": ib, "i_leak_extra_a": ix, "i_internal_leak_a": ii,
            "i_cap_a": [i - ib[k] - ix[k] - ii[k] for k in range(4)],
            "effective_esr_ohm": list(self.r_esr), "r_series_total_ohm": self.r_series,
            "p_charge_resistor_w": (i_sup * i_sup / self.gc) if self.gc else 0.0,
            "p_discharge_resistor_w": i_dis * vn, "p_series_loss_w": i * i * self.r_series,
            "p_heater_w": list(self.p_heater), "v_supply_v": self.v_supply, "ambient_c": self.ambient_c,
        }

    def conservation(self) -> dict:
        """Charge and energy balance vs. modeled loss terms (should be ~0)."""
        y = self.y
        caps = self.pv["capacitance_f"]
        charge_res = []
        for k in range(4):
            dq = caps[k] * (y[IV + k] - self.v0[k])
            expected = y[IQIN] - y[IQB + k] - y[IQX + k] - y[IQI + k] + self.clamp_charge[k]
            scale = max(abs(dq), abs(y[IQIN]), y[IQB + k], 1e-9)
            charge_res.append((dq - expected) / scale)
        de = self.cap_energy() - self.y0_cap_energy
        flows = (y[IE_SUP] - y[IE_RC] - y[IE_RD] - y[IE_RS] - y[IE_BL] - y[IE_LK] - y[IE_INT]
                 - self.clamp_energy)
        scale = max(abs(de), y[IE_SUP], y[IE_BL] + y[IE_LK] + y[IE_RD], 1e-12)
        return {
            "charge_residual_rel": charge_res,
            "energy_residual_rel": (de - flows) / scale,
            "delta_cap_energy_j": de, "supply_energy_j": y[IE_SUP], "charge_resistor_loss_j": y[IE_RC],
            "discharge_load_loss_j": y[IE_RD], "series_loss_j": y[IE_RS], "bleed_loss_j": y[IE_BL],
            "leak_loss_j": y[IE_LK], "internal_leak_loss_j": y[IE_INT], "heater_energy_from_5v_j": y[IE_HEAT],
            "clamp_events": self.clamp_events, "clamp_energy_j": self.clamp_energy,
            "simultaneous_charge_discharge_s": self.simultaneous_charge_discharge_s,
        }


# ---------------------------------------------------------------------------
# Closed-form hand-check anchors (spec 3.5); recomputed from parameters.
def equivalent_capacitance(caps) -> float:
    return 1.0 / sum(1.0 / c for c in caps)


def bleed_time_constant(c: float, r_bleed: float) -> float:
    return c * r_bleed


def charge_time_constant(r_charge: float, caps, r_extra: float = 0.0) -> float:
    return (r_charge + r_extra) * equivalent_capacitance(caps)


def initial_charge_current(v_supply: float, v_pack: float, r_charge: float, r_extra: float = 0.0) -> float:
    return max(0.0, (v_supply - v_pack) / (r_charge + r_extra))


def initial_discharge_current(v_pack: float, r_load: float, r_extra: float = 0.0) -> float:
    return -v_pack / (r_load + r_extra)


def anchors(pv: dict) -> dict:
    caps = pv["capacitance_f"]
    rc, rd = pv["charge_resistance_ohm"], pv["discharge_resistance_ohm"]
    i_ch = initial_charge_current(pv["v_supply_v"], 0.0, rc)
    i_dis = initial_discharge_current(4.8, rd)
    return {
        "c_equivalent_f": equivalent_capacitance(caps),
        "tau_bleed_s": [bleed_time_constant(caps[k], pv["bleed_resistance_ohm"][k]) for k in range(4)],
        "tau_charge_s": charge_time_constant(rc, caps),
        "i_charge_initial_a": i_ch, "p_charge_resistor_initial_w": i_ch * i_ch * rc,
        "i_discharge_at_4v8_a": i_dis, "p_discharge_at_4v8_w": i_dis * i_dis * rd,
        "p_heater_full_w": heater_power_w(255, pv["v_supply_v"], pv["heater_resistance_ohm"]),
        "i_bleed_at_1v2_a": 1.2 / pv["bleed_resistance_ohm"][0],
        "i_leak_extra_at_1v2_a": 1.2 / pv["leakage_fault_resistance_ohm"][0],
    }
