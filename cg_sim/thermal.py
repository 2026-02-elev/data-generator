# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Heater (R5 47R from +5V_Cell) and lumped cell thermal model.

C_th dT/dt = eta*P_heater + P_self - (T - T_amb)/R_th + sum_j k (T_j - T)

All thermal constants are MODEL_ASSUMPTION. The heater is powered from the
+5V_Cell rail: it NEVER appears as an electrical load on the cells.
"""
from __future__ import annotations

import math


def heater_power_w(pwm: int, v_supply: float, r_heater: float) -> float:
    """Average heater power for PWM 0..255 (duty = pwm/255)."""
    if not 0 <= pwm <= 255:
        raise ValueError("pwm must be 0..255")
    return (pwm / 255.0) * v_supply * v_supply / r_heater


def thermal_derivatives(T, Tn, ambient, p_in, c_th, r_th, k_couple, ntc_lag):
    """Return (dT, dTn) lists for the 4 cells.

    p_in: heat input per cell [W] (eta*P_heater + self heating).
    Adjacent cells (1-2, 2-3, 3-4) are coupled with conductance ``k_couple``.
    """
    dT = [0.0] * 4
    dTn = [0.0] * 4
    for i in range(4):
        q = p_in[i] - (T[i] - ambient) / r_th[i]
        if i > 0:
            q += k_couple * (T[i - 1] - T[i])
        if i < 3:
            q += k_couple * (T[i + 1] - T[i])
        dT[i] = q / c_th[i]
        dTn[i] = (T[i] - Tn[i]) / ntc_lag if ntc_lag > 0 else 0.0
    return dT, dTn


def steady_state_rise_k(pwm: int, v_supply: float, r_heater: float, eta: float, r_th: float) -> float:
    """Isolated-cell steady-state temperature rise (no coupling) for hand checks."""
    return eta * heater_power_w(pwm, v_supply, r_heater) * r_th


def time_constant_s(c_th: float, r_th: float) -> float:
    return c_th * r_th


def first_order_response(t: float, t0_c: float, t_inf_c: float, tau: float) -> float:
    return t_inf_c + (t0_c - t_inf_c) * math.exp(-t / tau)
