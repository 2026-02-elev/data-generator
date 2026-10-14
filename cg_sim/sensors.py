# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Sensor models: cumulative tap ADC (47k/43k, AREF 2.5V), NTC divider, INA219.

Truth -> analog input -> ADC raw counts.  The firmware-side conversions
(raw -> volts / degC + quality) are pure functions here so that the virtual
controller and the tests share exactly the same arithmetic.
"""
from __future__ import annotations

import math

import numpy as np

ADC_MAX = 1023
T0_K = 298.15

# temperature quality codes (protocol 5.2)
TQ_VALID, TQ_SAT_OPEN, TQ_SHORT_LOW, TQ_ADC_INVALID = 0, 1, 2, 3
TQ_NAMES = ("VALID", "SATURATED_OR_OPEN", "SHORT_OR_LOW", "ADC_INVALID")


# --------------------------------------------------------------------------- analog front end
def tap_adc_input_v(v_tap: float, r_top: float = 47000.0, r_bottom: float = 43000.0) -> float:
    return v_tap * r_bottom / (r_top + r_bottom)


def ideal_counts(v_adc: float, aref: float) -> float:
    if aref <= 0:
        return float(ADC_MAX)
    return v_adc / aref * ADC_MAX


def quantize(counts: float) -> int:
    return int(min(ADC_MAX, max(0, math.floor(counts + 0.5))))


def tap_raw_ideal(v_tap: float, aref: float = 2.5, r_top: float = 47000.0, r_bottom: float = 43000.0) -> int:
    """Noise-free raw count for a tap voltage: clip(round(V*43/90/Vref*1023))."""
    return quantize(ideal_counts(tap_adc_input_v(v_tap, r_top, r_bottom), aref))


def tap_saturation_voltage(aref: float = 2.5, r_top: float = 47000.0, r_bottom: float = 43000.0) -> float:
    return aref * (r_top + r_bottom) / r_bottom


def ntc_resistance(t_c: float, r25: float = 10000.0, beta: float = 3950.0) -> float:
    return r25 * math.exp(beta * (1.0 / (t_c + 273.15) - 1.0 / T0_K))


def ntc_tempout_v(t_c: float, v5: float = 5.0, pullup: float = 10000.0, r25: float = 10000.0,
                  beta: float = 3950.0, fault: str = "OK") -> float:
    """TEMP_OUT = V5 * R_ntc / (R7 + R_ntc). OPEN -> V5 (pull-up), SHORT -> 0V."""
    if fault == "OPEN":
        return v5
    if fault == "SHORT":
        return 0.0
    r = ntc_resistance(t_c, r25, beta)
    return v5 * r / (pullup + r)


def ntc_adc_input_v(v_tempout: float, revision: str, ratio: float = 0.5) -> float:
    if revision == "revised_divider_2p5v":
        return v_tempout * ratio
    return v_tempout                      # as built: TEMP_OUT directly on A4..A7


# --------------------------------------------------------------------------- firmware conversions
def raw_to_tap_v(raw: int, aref_nominal: float = 2.5, r_top: float = 47000.0, r_bottom: float = 43000.0,
                 gain_ppm: int = 1000000, offset_mv: int = 0) -> float:
    return raw * aref_nominal / ADC_MAX * (r_top + r_bottom) / r_bottom * gain_ppm / 1e6 + offset_mv / 1000.0


def raw_to_temp_c(raw: int, aref_nominal: float = 2.5, v5: float = 5.0, pullup: float = 10000.0,
                  r25: float = 10000.0, beta: float = 3950.0, revision: str = "original_direct_2p5v_aref",
                  ratio: float = 0.5) -> float | None:
    v = raw * aref_nominal / ADC_MAX
    if revision == "revised_divider_2p5v":
        v = v / ratio
    if v <= 0.0 or v >= v5:
        return None
    r = pullup * v / (v5 - v)
    return 1.0 / (1.0 / T0_K + math.log(r / r25) / beta) - 273.15


def classify_temp(raw: int, temp_c: float | None, aref_invalid: bool, stale: bool,
                  sat_raw: int = 1020, short_raw: int = 5) -> int:
    """Protocol 5.2 temperature quality code for one channel."""
    if aref_invalid or stale:
        return TQ_ADC_INVALID
    if raw >= sat_raw:
        return TQ_SAT_OPEN
    if raw <= short_raw:
        return TQ_SHORT_LOW
    if temp_c is None or not -40.0 <= temp_c <= 150.0:
        return TQ_ADC_INVALID
    return TQ_VALID


def ntc_saturation_temperature_c(aref: float = 2.5, v5: float = 5.0, pullup: float = 10000.0,
                                 r25: float = 10000.0, beta: float = 3950.0, sat_raw: int = 1020) -> float:
    """Temperature at/below which the as-built NTC channel reads raw >= sat_raw."""
    v = (sat_raw - 0.5) / ADC_MAX * aref
    r = pullup * v / (v5 - v)
    return 1.0 / (1.0 / T0_K + math.log(r / r25) / beta) - 273.15


# --------------------------------------------------------------------------- Nano ADC front end
class NanoAdcFrontEnd:
    """Produces A0..A7 raw counts (4-conversion averages) + bandgap raw from truth.

    The output of :meth:`sample` is the ONLY information the virtual controller
    receives about the plant.
    """

    def __init__(self, pv: dict, rng: np.random.Generator):
        self.pv = pv
        self.rng = rng
        self.aref_actual = float(pv["aref_actual_v"])
        self.sigma = float(pv["adc_noise_counts"]) if pv["simulate_sensor_noise"] else 0.0
        self.n_avg = int(pv["adc_oversample"])

    def _convert(self, ideal: float, ch: int, faults) -> int:
        if ch in faults.adc_stuck:
            return int(faults.adc_stuck[ch])
        sigma = self.sigma * faults.adc_noise_mult.get(ch, 1.0)
        if sigma > 0:
            noise = self.rng.normal(0.0, sigma, self.n_avg)
            vals = [quantize(ideal + float(x)) for x in noise]
        else:
            vals = [quantize(ideal)] * self.n_avg
        return int(math.floor(sum(vals) / len(vals) + 0.5))

    def sample(self, taps: list, ntc_temps: list, v_supply: float, faults) -> dict:
        pv = self.pv
        aref = self.aref_actual
        raw = [0] * 8
        for k in range(4):
            v_in = taps[k] * (1.0 + pv["tap_gain_error"][k]) + pv["tap_offset_v"][k]
            if k in faults.tap_open:                    # 8-pin harness / 47k open: 43k pull-down -> 0 V
                v_in = 0.0
            v_adc = tap_adc_input_v(max(v_in, 0.0), pv["tap_top_ohm"][k], pv["tap_bottom_ohm"][k])
            raw[k] = self._convert(ideal_counts(v_adc, aref), k, faults)
        for k in range(4):
            vt = ntc_tempout_v(ntc_temps[k], v_supply, pv["ntc_pullup_ohm"], pv["ntc_r25_ohm"], pv["ntc_beta_k"],
                               faults.ntc[k])
            v_adc = min(ntc_adc_input_v(vt, pv["sensor_revision"], pv["revised_divider_ratio"]), 5.5)
            raw[4 + k] = self._convert(ideal_counts(v_adc, aref), 4 + k, faults)
        bandgap = quantize(ideal_counts(pv["bandgap_v"], aref))
        return {"raw": raw, "bandgap_raw": bandgap}


# --------------------------------------------------------------------------- INA219 (Pi side)
class Ina219Model:
    """Virtual INA219 read by the Pi over I2C (never by the Nano)."""

    def __init__(self, pv: dict, rng: np.random.Generator):
        self.pv = pv
        self.rng = rng
        self.present = bool(pv["ina219_present"])
        self.sigma = float(pv["ina219_noise_a"]) if pv["simulate_sensor_noise"] else 0.0

    def read(self, i_true: float, faults) -> tuple[float | None, str]:
        """Return (raw register current in A (installation sign), quality)."""
        pv = self.pv
        if not self.present:
            return None, "INA219_UNAVAILABLE"
        if faults.offline:
            return None, "I2C_ERROR"
        if faults.error_prob > 0 and self.rng.random() < faults.error_prob:
            return None, "I2C_ERROR"
        gain = 1.0 + pv["ina219_gain_error"] + faults.gain_error_extra
        val = pv["ina219_install_sign"] * (i_true * gain + pv["ina219_offset_a"])
        if self.sigma > 0:
            val += float(self.rng.normal(0.0, self.sigma))
        if abs(val) > pv["ina219_range_a"]:
            return None, "OUT_OF_RANGE"
        lsb = pv["ina219_lsb_a"]
        return round(round(val / lsb) * lsb, 6), "VALID"
