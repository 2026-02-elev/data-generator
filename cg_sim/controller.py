# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Virtual Nano safety controller (spec-based re-implementation, not the MCU).

Mirrors the FSM, protection priority, thresholds, trip codes (0..15), command
semantics and frames of CG-UART-1.0 as documented in the new firmware's
docs/uart_protocol.md and docs/safety_states.md (§2 protection, §3 interlocks,
§3a harness checks, §3b NTC faults).  It ONLY sees the virtual ADC raw counts
produced by :class:`sensors.NanoAdcFrontEnd`; it never reads the truth plant.
Commanded outputs are GPIO commands; whether the virtual hardware applies them
is decided by the scheduler (delays/failures).

Hardware gates: the real default firmware build has every gate locked (ARM ->
ERR,HARDWARE_LOCKED).  The POWER gate includes the harness-map gate, so without
the map every actuator class is locked.  Here gates are unlocked only virtually
through ``virtual_model_mapping_assumed`` (POWER/ESR/LEAK) and additionally
``virtual_heater_safety_model_enabled`` (HEAT).  Physical verification flags in
CGV stay 0; HOST_SIM_BUILD is set.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import FIRMWARE_EMULATED, PROTOCOL_VERSION
from . import protocol as P
from .sensors import TQ_ADC_INVALID, TQ_SAT_OPEN, TQ_SHORT_LOW, TQ_VALID, classify_temp, raw_to_tap_v, raw_to_temp_c

MAP_VER = "PCB2-20260918-R2"
PRE_SYNC_ALLOWED = {"SYNC", "PING", "STATUS", "RAW", "CAL", "OFF", "TRIP"}
RESET_FLAG = {"POWER_ON": 1, "EXTERNAL": 2, "BROWNOUT": 4, "WATCHDOG": 8}
FW_TOP, FW_BOTTOM, FW_V5 = 47000.0, 43000.0, 5.0     # firmware NOMINAL calibration constants
NTC_FAULT_CODES = (TQ_SHORT_LOW, TQ_ADC_INVALID)        # "distinguishable" NTC faults (safety_states 3b)


@dataclass
class Gates:
    power: bool = False
    esr: bool = False
    leak: bool = False
    heat: bool = False

    @classmethod
    def from_flags(cls, mapping_assumed: bool, heater_safety_model: bool) -> "Gates":
        m = bool(mapping_assumed)             # POWER also needs the harness map gate
        return cls(power=m, esr=m, leak=m, heat=m and bool(heater_safety_model))

    def all_locked(self) -> bool:
        return not (self.power or self.esr or self.leak or self.heat)


class VirtualNano:
    def __init__(self, pv: dict, gates: Gates):
        self.pv = pv
        self.gates = gates
        self.revision = pv["sensor_revision"]
        self.events: list[dict] = []          # every CGE generated (consumed by the scheduler)
        self.cmd_log: list[dict] = []         # every command handled
        self.assembler = P.LineAssembler()
        self.boot_us = 0
        self.up = False
        self._reset_ram()

    # ------------------------------------------------------------------ helpers
    def _reset_ram(self) -> None:
        self.state = "BOOT_SAFE"
        self.trip = 0
        self.charge = self.discharge = self.relay = False
        self.esr = [False] * 4
        self.leak = [False] * 4
        self.heat = [0] * 4
        self.req = {"CHARGE": 0, "DISCHARGE": 0, "ESR": [0] * 4, "LEAK": [0] * 4, "HEAT": [0] * 4}
        self.t_start: dict = {}
        self.last_stop_us = {"CHARGE": -10**15, "DISCHARGE": -10**15}
        self.pending: dict = {}               # which -> due time of MOS ON (relay settle)
        self.relay_off_due: int | None = None
        self.synced = False
        self.last_seq = 0
        self.last_cmd_seq = -1
        self.cached_cga: str | None = None
        self.last_hb_us: int | None = None
        self.event_seq = 0
        self.tel_seq = int(self.pv["telemetry_seq_start"])
        self.last_tel_seq = None
        self.loop_overruns = 0
        self.missed = 0
        self.meas: dict | None = None
        self.prev_taps: list | None = None
        self.last_sample_us: int | None = None
        self.post_n = 0                       # power-on self test (firmware Controller::*SelfTest)
        self.post_at_boot = True
        self.post_vq = 0
        self.post_ntc_fault = self.post_ntc_sat = False
        self.post_min = [0] * 5
        self.post_max = [0] * 5
        self.post_fail = 0                    # latched locking fail bits
        self.post_warn = 0
        self.noresp: tuple | None = None      # (t_on_us, pack0) while CHARGE_NO_RESPONSE is armed
        self.reset_flags = 0
        self.boot_trip = 0
        self.seq_gaps = 0
        self.assembler = P.LineAssembler()

    def millis(self, t_us: int) -> int:
        f = 1.0 + self.pv["nano_clock_ppm"] * 1e-6
        return int((t_us - self.boot_us) * f // 1000)

    def _ev(self, t_us: int, code: str, cell: int, req: int, cmd: int, reason: str, out: list) -> None:
        ms = self.millis(t_us)
        out.append(P.cge(self.event_seq, ms, code, cell, req, cmd, reason))
        self.events.append({"t_us": t_us, "event_seq": self.event_seq, "millis": ms, "code": code, "cell_id": cell,
                            "requested": req, "commanded": cmd, "reason": reason})
        self.event_seq = (self.event_seq + 1) & 0xFFFF

    def _set_state(self, t_us: int, new: str, out: list) -> None:
        if new != self.state:
            old = self.state
            self.state = new
            self._ev(t_us, "STATE", 0, P.STATE_NUM[old], P.STATE_NUM[new], new, out)

    def outputs(self) -> tuple:
        return (self.charge, self.discharge, self.relay, tuple(self.esr), tuple(self.leak), tuple(self.heat))

    def any_output(self) -> bool:
        # Like the firmware's OutputState::anyOn(): a closed pack relay keeps the state ACTIVE.
        return (self.charge or self.discharge or self.relay or bool(self.pending) or any(self.esr) or any(self.leak)
                or any(self.heat))

    def armed(self) -> bool:
        return self.state in ("ARMED", "ACTIVE")

    def _update_active(self, t_us: int, out: list) -> None:
        if self.armed():
            self._set_state(t_us, "ACTIVE" if (self.any_output() or self.pending) else "ARMED", out)

    def _idle_state(self) -> str:
        """READY vs LOCKED: LOCKED when every gate is locked or the measurement is not trustworthy."""
        if self.gates.all_locked() or self.post_fail:
            return "LOCKED"
        m = self.meas
        if m is None or m["vq"] & (P.VQ_AREF_INVALID | P.VQ_TAP_INVERSION | P.VQ_STALE):
            return "LOCKED"
        return "READY"

    def meas_invalid(self) -> bool:
        return self.meas is None or bool(self.meas["vq"] & P.VQ_ERROR_MASK)

    def ntc_fault(self) -> bool:
        """Distinguishable NTC fault (SHORT_OR_LOW / ADC_INVALID) on a present sample with valid AREF."""
        m = self.meas
        return (m is not None and self.missed == 0 and not (m["vq"] & P.VQ_AREF_INVALID)
                and any(c in NTC_FAULT_CODES for c in m["tcodes"]))

    def next_due(self) -> int | None:
        dues = list(self.pending.values()) + ([self.relay_off_due] if self.relay_off_due is not None else [])
        return min(dues) if dues else None

    # ------------------------------------------------------------------ outputs
    def _power_on_now(self, t_us: int, which: str, out: list) -> None:
        if which == "CHARGE":
            self.charge = True
            pack = self.meas["pack_v"] if self.meas else None
            self.noresp = (t_us, pack) if (pack is not None and pack < self.pv["charge_noresp_pack_v"]) else None
        else:
            self.discharge = True
        self.t_start[which] = t_us
        self._ev(t_us, f"{which}_START", 0, 1, 1, "HOST", out)

    def _relay_after_power_off(self, t_us: int) -> None:
        if not (self.charge or self.discharge or self.pending) and self.relay:
            due = t_us + int(round(self.pv["relay_settle_s"] * 1e6))
            if due <= t_us:
                self.relay_off_due = t_us
            elif self.relay_off_due is None:
                self.relay_off_due = due

    def on_timer(self, t_us: int) -> list[str]:
        """Relay sequencer: MOS ON after relay settle, relay OFF after MOS OFF."""
        out: list[str] = []
        if not self.up:
            return out
        for which in [w for w, due in self.pending.items() if due <= t_us]:
            self.pending.pop(which)
            if self.armed() and self.relay:
                self._power_on_now(t_us, which, out)
        if self.relay_off_due is not None and self.relay_off_due <= t_us:
            self.relay_off_due = None
            if self.relay and not (self.charge or self.discharge or self.pending):
                self.relay = False
                self._ev(t_us, "RELAY_OFF", 0, 0, 0, "SEQUENCER", out)
        self._update_active(t_us, out)
        return out

    def _stop_power(self, t_us: int, which: str, reason: str, out: list) -> bool:
        was_pending = self.pending.pop(which, None) is not None
        on = self.charge if which == "CHARGE" else self.discharge
        if on:
            if which == "CHARGE":
                self.charge = False
                self.noresp = None
            else:
                self.discharge = False
            self.last_stop_us[which] = t_us
            self.t_start.pop(which, None)
            self._ev(t_us, f"{which}_STOP", 0, 1, 0, reason, out)  # firmware: requested=1, commanded=0
        self._relay_after_power_off(t_us)
        return on or was_pending

    def _stop_cell(self, t_us: int, kind: str, i: int, reason: str, out: list) -> bool:
        arr = {"ESR": self.esr, "LEAK": self.leak, "HEAT": self.heat}[kind]
        if not arr[i]:
            return False
        was = int(arr[i]) if kind == "HEAT" else 1  # firmware: previous PWM for HEAT, 1 otherwise
        arr[i] = 0 if kind == "HEAT" else False
        self.t_start.pop((kind, i), None)
        self._ev(t_us, f"{kind}_STOP", i + 1, was, 0, reason, out)
        return True

    def _all_off(self, t_us: int, reason: str, out: list) -> None:
        self._stop_power(t_us, "CHARGE", reason, out)
        self._stop_power(t_us, "DISCHARGE", reason, out)
        self.pending.clear()
        for kind in ("ESR", "LEAK", "HEAT"):
            for i in range(4):
                self._stop_cell(t_us, kind, i, reason, out)
        # Firmware allOff(): MOSFETs are already off, the relay opens at once (no settle delay).
        self.relay_off_due = None
        if self.relay:
            self.relay = False
            self._ev(t_us, "RELAY_OFF", 0, 0, 0, reason, out)

    def _trip(self, t_us: int, code: str, out: list) -> None:
        if self.state == "TRIPPED":
            self._all_off(t_us, "TRIP", out)
            return
        was_armed = self.armed()
        self._ev(t_us, "TRIP", 0, 0, 0, code, out)  # firmware order: TRIP, stops, RELAY_OFF, DISARM, STATE
        self._all_off(t_us, "TRIP", out)
        if was_armed:
            self._ev(t_us, "DISARM", 0, 0, 0, "TRIP", out)
        self.trip = P.TRIP_CODE[code]
        self._set_state(t_us, "TRIPPED", out)

    # ------------------------------------------------------------------ boot / sampling
    def boot(self, t_us: int, reason: str = "POWER_ON") -> list[str]:
        self._reset_ram()
        self.boot_us = t_us
        self.up = True
        self.reset_flags = RESET_FLAG.get(reason, 0)
        self.boot_trip = {"WATCHDOG": P.TRIP_CODE["WATCHDOG_RESET"],
                          "BROWNOUT": P.TRIP_CODE["BROWNOUT_RESET"]}.get(reason, 0)
        # Same order and fields as the firmware's Controller::begin(): CGV first,
        # then BOOT with requested = MCUSR reset flags, then the self test starts.
        out: list[str] = [P.cgv(FIRMWARE_EMULATED, PROTOCOL_VERSION, MAP_VER, self.cgv_flags())]
        self._ev(t_us, "BOOT", 0, self.reset_flags, 0, reason if reason in RESET_FLAG else "UNKNOWN", out)
        self._post_start(t_us, True, out)
        return out

    def power_loss(self) -> None:
        self.up = False
        self.charge = self.discharge = self.relay = False
        self.esr = [False] * 4
        self.leak = [False] * 4
        self.heat = [0] * 4
        self.pending.clear()
        self.relay_off_due = None

    def cgv_flags(self) -> int:
        f = 1 << P.CGV_BIT["HOST_SIM_BUILD"]
        if self.revision == "revised_divider_2p5v":
            f |= 1 << P.CGV_BIT["NTC_HW_REVISED"]     # virtual sensor revision only
        for name, ok in (("POWER_UNLOCKED", self.gates.power), ("ESR_UNLOCKED", self.gates.esr),
                         ("LEAK_UNLOCKED", self.gates.leak), ("HEAT_UNLOCKED", self.gates.heat)):
            if ok:
                f |= 1 << P.CGV_BIT[name]
        return f

    def _process_adc(self, t_us: int, adc: dict) -> dict:
        pv = self.pv
        raw, bg = adc["raw"], adc["bandgap_raw"]
        aref = pv["aref_v"]
        aref_bad = not (pv["bandgap_valid_min"] <= bg <= pv["bandgap_valid_max"])
        taps = [raw_to_tap_v(raw[k], aref, FW_TOP, FW_BOTTOM) for k in range(4)]
        sat = [raw[k] >= pv["adc_saturation_raw"] for k in range(4)]
        vq = 0
        if any(sat):
            vq |= P.VQ_ADC_SATURATED
        if any(taps[k] < taps[k - 1] - pv["tap_inversion_margin_v"] for k in range(1, 4)):
            vq |= P.VQ_TAP_INVERSION
        if aref_bad:
            vq |= P.VQ_AREF_INVALID
        if taps[3] < pv["pack_near_zero_v"]:
            vq |= P.VQ_PACK_NEAR_ZERO
        cells_mv, cells_v = [], []
        for k in range(4):
            prev = taps[k - 1] if k else 0.0
            invalid = sat[k] or (k > 0 and sat[k - 1]) or aref_bad
            if invalid:
                cells_mv.append(P.SENTINEL)
                cells_v.append(None)
            else:
                mv = int(round((taps[k] - prev) * 1000.0))
                cells_mv.append(mv)
                cells_v.append(mv / 1000.0)
        tcodes, temps_cc, temps = [], [], []
        for k in range(4):
            r = raw[4 + k]
            tc = raw_to_temp_c(r, aref, FW_V5, pv["ntc_pullup_ohm"], pv["ntc_r25_ohm"], pv["ntc_beta_k"],
                               self.revision, pv["revised_divider_ratio"])
            code = classify_temp(r, tc, aref_bad, False, pv["adc_saturation_raw"], pv["ntc_short_raw"])
            tcodes.append(code)
            if code == TQ_VALID:
                cc = int(round(tc * 100.0))
                temps_cc.append(cc)
                temps.append(cc / 100.0)
            else:
                temps_cc.append(P.SENTINEL)
                temps.append(None)
        pack_v = None if (sat[3] or aref_bad) else taps[3]
        return {"t_us": t_us, "millis": self.millis(t_us), "raw": list(raw), "bandgap": bg, "taps": taps,
                "vq": vq, "cells_mv": cells_mv, "cells_v": cells_v, "pack_v": pack_v, "tcodes": tcodes,
                "temps_cc": temps_cc, "temps": temps, "aref_bad": aref_bad}

    def on_sample(self, t_us: int, adc: dict | None) -> list[str]:
        """5Hz loop. ``adc`` is None when the sample is dropped (loop stall)."""
        out: list[str] = []
        if not self.up:
            return out
        self.prev_taps = None
        if adc is None:
            self.missed += 1
            self.loop_overruns += 1
        else:
            if self.meas is not None and self.missed == 0 and not self.meas["aref_bad"]:
                self.prev_taps = self.meas["taps"]
            self.missed = 0
            self.meas = self._process_adc(t_us, adc)
            self.last_sample_us = t_us
        if self.meas is not None and self.missed >= self.pv["stale_periods"]:
            self.meas = dict(self.meas, vq=self.meas["vq"] | P.VQ_STALE)
        if self.state in ("BOOT_SAFE", "SELF_TEST"):
            if self.state == "BOOT_SAFE":
                self._set_state(t_us, "SELF_TEST", out)
            if adc is not None:
                self._post_accumulate()
            if self.post_n < int(self.pv["self_test_samples"]):
                return out
            self._post_finish(t_us, out)
            if self.boot_trip and self.post_at_boot:
                self.trip = self.boot_trip
                self._ev(t_us, "TRIP", 0, 0, 0, P.TRIP_NAMES[self.trip], out)
                self._set_state(t_us, "TRIPPED", out)
                return out
            self._set_state(t_us, self._idle_state(), out)
        self._protect(t_us, adc is not None, out)
        return out

    # ------------------------------------------------------------------ power-on self test
    def _post_start(self, t_us: int, at_boot: bool, out: list) -> None:
        self.post_n = 0
        self.post_at_boot = at_boot
        self.post_vq = 0
        self.post_ntc_fault = self.post_ntc_sat = False
        self._set_state(t_us, "SELF_TEST", out)

    def _post_accumulate(self) -> None:
        m = self.meas
        vals = [m["raw"][k] for k in range(4)] + [m["bandgap"]]
        for i, v in enumerate(vals):
            if self.post_n == 0 or v < self.post_min[i]:
                self.post_min[i] = v
            if self.post_n == 0 or v > self.post_max[i]:
                self.post_max[i] = v
        self.post_vq |= m["vq"]
        aref_ok = not (m["vq"] & P.VQ_AREF_INVALID)
        if aref_ok and any(c in NTC_FAULT_CODES for c in m["tcodes"]):
            self.post_ntc_fault = True
        if any(c == TQ_SAT_OPEN for c in m["tcodes"]):
            self.post_ntc_sat = True
        self.post_n += 1

    def _calibration_plausible(self) -> bool:
        pv = self.pv  # the constants reported by CAL (NOMINAL set)
        return (2400 <= int(round(pv["aref_v"] * 1000)) <= 2600 and 2500 <= int(pv["ntc_beta_k"]) <= 5000
                and 1000 <= int(pv["ntc_r25_ohm"]) <= 60000 and 1000 <= int(pv["ntc_pullup_ohm"]) <= 60000)

    def _post_finish(self, t_us: int, out: list) -> None:
        fail = 0
        for bit, name in ((P.VQ_AREF_INVALID, "AREF"), (P.VQ_ADC_SATURATED, "ADC_SATURATED"),
                          (P.VQ_TAP_INVERSION, "TAP_INVERSION")):
            if self.post_vq & bit:
                fail |= P.STF[name]
        if any(hi - lo > self.pv["self_test_max_spread_raw"] for lo, hi in zip(self.post_min, self.post_max)):
            fail |= P.STF["ADC_UNSTABLE"]
        if self.post_ntc_fault:
            fail |= P.STF["NTC_FAULT"]
        if not self._calibration_plausible():
            fail |= P.STF["CALIBRATION"]
        if self.post_at_boot and self.boot_trip:
            fail |= P.STF["RESET_CAUSE"]
        warn = P.STW["CAL_NOMINAL"] | P.STW["SIM_OR_BENCH"]   # NOMINAL constants, HOST_SIM_BUILD
        if self.post_vq & P.VQ_PACK_NEAR_ZERO:
            warn |= P.STW["PACK_NEAR_ZERO"]
        if self.post_ntc_sat:
            warn |= P.STW["NTC_SATURATED"]
        if self.gates.all_locked():
            warn |= P.STW["HW_LOCKED"]
        self.post_fail = fail & P.STF_LOCKING
        self.post_warn = warn
        self._ev(t_us, "SELF_TEST", 0, fail, warn, "FAIL" if fail else ("WARN" if warn else "PASS"), out)

    def _protect(self, t_us: int, present: bool, out: list) -> None:
        """Protection in the firmware priority order (safety_states.md §2)."""
        pv, m = self.pv, self.meas
        if self.state == "TRIPPED":
            return
        armed = self.armed()
        # timers first (every loop)
        if armed:
            if self.last_hb_us is None or t_us - self.last_hb_us >= pv["heartbeat_timeout_s"] * 1e6 - 0.5:
                return self._trip(t_us, "HEARTBEAT_TIMEOUT", out)
            if self.last_sample_us is None or t_us - self.last_sample_us > pv["stale_trip_s"] * 1e6 + 0.5:
                return self._trip(t_us, "STALE_SAMPLE", out)
        if m is None or not present:
            if not armed and self.state in ("READY", "LOCKED"):
                self._set_state(t_us, self._idle_state(), out)
            return
        vq = m["vq"]
        if vq & P.VQ_AREF_INVALID:                                      # 1 (READY -> LOCKED)
            if armed:
                return self._trip(t_us, "AREF_INVALID", out)
            if self.state in ("READY", "LOCKED"):
                self._set_state(t_us, self._idle_state(), out)
            return
        if vq & P.VQ_ADC_SATURATED:                                     # 2 (all states after SELF_TEST)
            return self._trip(t_us, "ADC_SATURATED", out)
        if m["pack_v"] is not None and m["pack_v"] >= pv["trip_pack_v"]:  # 3
            return self._trip(t_us, "PACK_OV", out)
        valid_cells = [c for c in m["cells_v"] if c is not None]
        if any(c >= pv["trip_cell_v"] for c in valid_cells):           # 4
            return self._trip(t_us, "CELL_OV", out)
        if vq & P.VQ_TAP_INVERSION and armed:                           # 5
            return self._trip(t_us, "TAP_INVERSION", out)
        if any(m["tcodes"][k] == TQ_VALID and m["temps"][k] >= pv["trip_temp_c"] for k in range(4)):  # 6
            return self._trip(t_us, "OVER_TEMP", out)
        if self.any_output() and self.ntc_fault():                      # 6a
            return self._trip(t_us, "TEMP_SENSOR_FAULT", out)
        if self.charge and self.prev_taps is not None and \
                any(p - c > pv["tap_step_drop_v"] for p, c in zip(self.prev_taps, m["taps"])):   # 6b
            return self._trip(t_us, "TAP_STEP", out)
        if self.charge and self.noresp is not None and \
                t_us - self.noresp[0] >= pv["charge_noresp_window_s"] * 1e6 - 0.5:          # 6c
            t_on, pack0 = self.noresp
            self.noresp = None
            if m["pack_v"] is None or m["pack_v"] - pack0 < pv["charge_noresp_min_rise_v"]:
                return self._trip(t_us, "CHARGE_NO_RESPONSE", out)
        if not armed and self.state in ("READY", "LOCKED"):
            self._set_state(t_us, self._idle_state(), out)
        # normal stops (no auto restart)                                # 7-9
        if self.charge:
            if m["pack_v"] is not None and m["pack_v"] >= pv["normal_stop_pack_v"]:
                self._stop_power(t_us, "CHARGE", "PACK_LIMIT", out)
            elif any(c >= pv["normal_stop_cell_v"] for c in valid_cells):
                self._stop_power(t_us, "CHARGE", "CELL_LIMIT", out)
        if self.discharge and any(c <= pv["discharge_stop_cell_v"] for c in valid_cells):
            self._stop_power(t_us, "DISCHARGE", "CELL_UNDERVOLTAGE", out)
        for k in range(4):                                              # 10-11
            if self.heat[k]:
                if m["tcodes"][k] != TQ_VALID:
                    self._stop_cell(t_us, "HEAT", k, "TEMP_INVALID", out)
                elif m["temps"][k] >= pv["heat_soft_off_c"]:
                    self._stop_cell(t_us, "HEAT", k, "TEMP_SOFT_LIMIT", out)
        limits = {"CHARGE": pv["max_charge_s"], "DISCHARGE": pv["max_discharge_s"], "ESR": pv["max_esr_s"],
                  "LEAK": pv["max_leak_s"], "HEAT": pv["max_heat_s"]}
        for key, t0 in list(self.t_start.items()):
            kind = key if isinstance(key, str) else key[0]
            if t_us - t0 >= limits[kind] * 1e6:
                if isinstance(key, str):
                    self._stop_power(t_us, key, "TIMEOUT", out)
                else:
                    self._stop_cell(t_us, key[0], key[1], "TIMEOUT", out)
        self._update_active(t_us, out)

    # ------------------------------------------------------------------ telemetry
    def telemetry(self, t_us: int) -> list[str]:
        if not self.up:
            return []
        pv = self.pv
        m = self.meas
        stale = m is None or self.missed >= pv["stale_periods"]
        if m is None:
            cells, temps, tcodes, vq, ms = [P.SENTINEL] * 4, [P.SENTINEL] * 4, [3] * 4, P.VQ_STALE, self.millis(t_us)
        else:
            vq = m["vq"] | (P.VQ_STALE if stale else 0)
            cells = [P.SENTINEL] * 4 if stale else m["cells_mv"]
            temps = [P.SENTINEL] * 4 if stale else m["temps_cc"]
            tcodes = [3] * 4 if stale else m["tcodes"]
            ms = m["millis"]
        tq = sum((tcodes[k] & 3) << (2 * k) for k in range(4))
        vals = {"seq": self.tel_seq, "millis": ms, "v1_mV": cells[0], "v2_mV": cells[1], "v3_mV": cells[2],
                "v4_mV": cells[3], "t1_cC": temps[0], "t2_cC": temps[1], "t3_cC": temps[2], "t4_cC": temps[3],
                "charge": int(self.charge), "discharge": int(self.discharge), "armed": int(self.armed()),
                "esrMask": sum(1 << k for k in range(4) if self.esr[k]),
                "leakMask": sum(1 << k for k in range(4) if self.leak[k]),
                "heat1": self.heat[0], "heat2": self.heat[1], "heat3": self.heat[2], "heat4": self.heat[3],
                "trip": self.trip, "voltageQuality": vq, "tempQualityMask": tq}
        frames = [P.cgt(vals), P.cgs(self._cgs_values(t_us, self.tel_seq))]
        self.last_tel_seq = self.tel_seq
        self.tel_seq = (self.tel_seq + 1) & 0xFFFF
        return frames

    def lock_mask(self) -> int:
        lock = 0
        if not self.gates.power:
            lock |= P.LOCK_POWER
        if not self.gates.esr:
            lock |= P.LOCK_ESR
        if not self.gates.leak:
            lock |= P.LOCK_LEAK
        if not self.gates.heat:
            lock |= P.LOCK_HEAT
        if self.meas_invalid():
            lock |= P.LOCK_MEAS_INVALID
        if not self.synced:
            lock |= P.LOCK_NOSYNC
        if self.ntc_fault():
            lock |= P.LOCK_TEMP_SENSOR_FAULT
        if self.post_fail:
            lock |= P.LOCK_SELF_TEST_FAILED
        return lock

    def _cgs_values(self, t_us: int, seq: int) -> dict:
        hb = 999999 if self.last_hb_us is None else min(999999, (t_us - self.last_hb_us) // 1000)
        a = self.assembler
        return {"seq": seq, "millis": self.millis(t_us), "state": self.state, "trip": self.trip,
                "relay": int(self.relay), "lockMask": self.lock_mask(), "hbAge_ms": hb,
                "lastCmdSeq": self.last_cmd_seq, "rxOk": a.rx_ok & 0xFFFF, "rxCrcErr": a.rx_crc_err & 0xFFFF,
                "rxFormatErr": a.rx_format_err & 0xFFFF, "rxOverflow": a.rx_overflow & 0xFFFF,
                "resetFlags": self.reset_flags, "loopOverruns": self.loop_overruns & 0xFFFF, "freeRam": 0,
                "bandgapRaw": self.meas["bandgap"] if self.meas else 0}

    # ------------------------------------------------------------------ commands
    def receive(self, t_us: int, text: str) -> list[str]:
        """Bytes from the Pi (possibly corrupted) -> response frames."""
        if not self.up:
            return []
        out: list[str] = []
        for payload in self.assembler.feed(text):
            out.extend(self.handle_payload(t_us, payload))
        return out

    def handle_payload(self, t_us: int, payload: str) -> list[str]:
        parts = payload.split(",")
        if parts[0] != "CGC" or len(parts) < 3:
            return [P.cga(-1, False, "BAD_FORMAT")]
        try:
            seq = P.parse_int(parts[1], signed=False)
            if seq > 65535:
                raise P.ProtocolError("FORMAT", "seq range")
        except P.ProtocolError:
            return [P.cga(-1, False, "BAD_FORMAT")]
        cmd, args = parts[2], parts[3:]
        if cmd not in P.COMMANDS or cmd == "BENCH":
            return self._log(t_us, seq, cmd, args, [P.cga(seq, False, "UNKNOWN_CMD")], False)
        if len(args) != P.CMD_ARGC[cmd]:
            return self._log(t_us, seq, cmd, args, [P.cga(seq, False, "BAD_FORMAT")], False)
        try:
            iargs = [P.parse_int(a, signed=False) for a in args]
        except P.ProtocolError:
            return self._log(t_us, seq, cmd, args, [P.cga(seq, False, "BAD_FORMAT")], False)

        if cmd == "SYNC":
            out: list[str] = []
            self._all_off(t_us, "SYNC", out)
            if self.armed():
                self._ev(t_us, "DISARM", 0, 0, 0, "SYNC", out)
                self._set_state(t_us, self._idle_state(), out)
            self.synced = True
            self.last_seq = seq
            self.last_cmd_seq = seq
            self._ev(t_us, "SYNC", 0, seq & 0x7FFF, 0, "HOST", out)
            ack = P.cga(seq, True, "NONE")
            self.cached_cga = ack
            self.last_hb_us = t_us
            return self._log(t_us, seq, cmd, args, [ack] + out +
                             [P.cgv(FIRMWARE_EMULATED, PROTOCOL_VERSION, MAP_VER, self.cgv_flags())], True)

        old_seq = False
        if not self.synced:
            if cmd not in PRE_SYNC_ALLOWED:
                return self._log(t_us, seq, cmd, args, [P.cga(seq, False, "NOSYNC")], False)
        else:
            d = (seq - self.last_seq) % 65536
            if d == 0:
                if cmd in ("OFF", "TRIP"):
                    extra: list[str] = []
                    self._execute(t_us, seq, cmd, iargs, extra)
                    return self._log(t_us, seq, cmd, args, [self.cached_cga or P.cga(seq, True, "NONE")] + extra,
                                     True, duplicate=True)
                return self._log(t_us, seq, cmd, args, [self.cached_cga or P.cga(seq, False, "BAD_STATE")], False,
                                 duplicate=True)
            if d >= 32768:
                if cmd in ("OFF", "TRIP"):
                    old_seq = True
                else:
                    return self._log(t_us, seq, cmd, args, [P.cga(seq, False, "OLDSEQ")], False)
            else:
                if d > 1:
                    self.seq_gaps += 1
                self.last_seq = seq
        extra = []
        ok, detail, tail = self._execute(t_us, seq, cmd, iargs, extra)
        if old_seq:
            detail = "OLDSEQ"
        ack = P.cga(seq, ok, detail)
        if self.synced and not old_seq:
            self.cached_cga = ack
        if ok and not old_seq:
            self.last_cmd_seq = seq
            self.last_hb_us = t_us
        return self._log(t_us, seq, cmd, args, [ack] + extra + tail, ok)

    def _log(self, t_us, seq, cmd, args, frames, ok, duplicate=False):
        self.cmd_log.append({"t_us": t_us, "seq": seq, "cmd": cmd, "args": list(args), "ok": ok,
                             "response": frames[0], "duplicate": duplicate})
        return frames

    def _execute(self, t_us: int, seq: int, cmd: str, a: list, out: list):
        """Run a command; returns (ok, detail_or_reason, tail_frames). CGE frames go to ``out``."""
        pv = self.pv
        if cmd == "PING":
            return True, "NONE", []
        if cmd == "STATUS":
            seq_s = self.last_tel_seq if self.last_tel_seq is not None else self.tel_seq
            return True, "NONE", [P.cgs(self._cgs_values(t_us, seq_s))]
        if cmd == "RAW":
            raw = self.meas["raw"] if self.meas else [0] * 8
            return True, "NONE", [P.cgd(seq, raw)]
        if cmd == "CAL":
            vals = {"seq": seq, "calSource": "NOMINAL", "calId": "NONE", "aref_mV": int(round(pv["aref_v"] * 1000)),
                    "v5_mV": 5000, "gain0_ppm": 1000000, "gain1_ppm": 1000000, "gain2_ppm": 1000000,
                    "gain3_ppm": 1000000, "off0_mV": 0, "off1_mV": 0, "off2_mV": 0, "off3_mV": 0,
                    "ntcB_K": int(pv["ntc_beta_k"]), "ntcR25_ohm": int(pv["ntc_r25_ohm"])}
            return True, "NONE", [P.cgk(vals)]
        if cmd == "OFF":
            self._all_off(t_us, "OFF", out)
            if self.armed():
                self._ev(t_us, "DISARM", 0, 0, 0, "OFF", out)
                self._set_state(t_us, self._idle_state(), out)
            return True, "NONE", []  # firmware: OFF always answers NONE
        if cmd == "TRIP":
            if self.state == "TRIPPED":
                self._all_off(t_us, "TRIP", out)
                return True, "NONE", []
            self._trip(t_us, "HOST_TRIP", out)
            return True, "NONE", []
        if cmd == "RESET":
            if self.state != "TRIPPED":
                return True, "NOT_TRIPPED", []
            m = self.meas
            ok = (m is not None and not (m["vq"] & P.VQ_ERROR_MASK) and m["pack_v"] is not None
                  and m["pack_v"] < pv["trip_pack_v"]
                  and all(c is not None and c < pv["trip_cell_v"] for c in m["cells_v"])
                  and all(m["temps"][k] < pv["rearm_temp_c"] for k in range(4) if m["tcodes"][k] == TQ_VALID))
            if not ok:
                return False, "RESET_BLOCKED", []
            self.trip = 0
            self.boot_trip = 0
            self._ev(t_us, "RESET", 0, 1, 1, "HOST", out)
            self._set_state(t_us, self._idle_state(), out)
            return True, "NONE", []
        if cmd == "ARM":
            if self.state == "TRIPPED":
                return False, "TRIPPED", []
            if self.armed():
                return True, "ALREADY", []
            # firmware cmdArm() order
            if self.meas_invalid():
                return False, "MEAS_INVALID", []
            if self.post_fail:
                return False, "SELF_TEST_FAILED", []
            if self.state == "LOCKED":
                return False, "HARDWARE_LOCKED", []
            if self.state != "READY":
                return False, "BAD_STATE", []
            self._ev(t_us, "ARM", 0, 1, 1, "HOST", out)
            self._set_state(t_us, "ARMED", out)
            return True, "NONE", []
        if cmd == "SELFTEST":
            if self.state == "TRIPPED":
                return False, "TRIPPED", []
            if self.state in ("BOOT_SAFE", "SELF_TEST"):
                return True, "PENDING", []  # the running check's result follows
            if self.armed() or self.any_output() or self.state not in ("READY", "LOCKED"):
                return False, "BAD_STATE", []
            self._post_start(t_us, False, out)
            return True, "PENDING", []
        if cmd in ("CHARGE", "DISCHARGE"):
            return self._cmd_power(t_us, cmd, a[0], out)
        if cmd in ("ESR", "LEAK", "HEAT"):
            return self._cmd_cell(t_us, cmd, a[0], a[1], out)
        return False, "UNKNOWN_CMD", []

    def _cmd_power(self, t_us: int, which: str, on: int, out: list):
        pv = self.pv
        if on not in (0, 1):
            return False, "BAD_ARGS", []
        if on == 0:
            self.req[which] = 0
            stopped = self._stop_power(t_us, which, "HOST", out)
            self._update_active(t_us, out)
            return True, "NONE" if stopped else "ALREADY", []
        if self.state == "TRIPPED":
            return False, "TRIPPED", []
        if not self.armed():
            return False, "NOT_ARMED", []
        if not self.gates.power:
            return False, "HARDWARE_LOCKED", []
        if self.meas_invalid():
            return False, "MEAS_INVALID", []
        if self.ntc_fault():
            return False, "TEMP_INVALID", []
        other = "DISCHARGE" if which == "CHARGE" else "CHARGE"
        if (self.discharge if which == "CHARGE" else self.charge) or other in self.pending:
            return False, "CONFLICT", []
        if t_us - self.last_stop_us[other] < pv["deadtime_s"] * 1e6:
            return False, "DEADTIME", []
        m = self.meas
        cells = [c for c in m["cells_v"] if c is not None]
        if which == "CHARGE" and ((m["pack_v"] is not None and m["pack_v"] >= pv["normal_stop_pack_v"])
                                  or any(c >= pv["normal_stop_cell_v"] for c in cells)):
            return False, "LIMIT", []
        if which == "DISCHARGE" and any(c <= pv["discharge_stop_cell_v"] for c in cells):
            return False, "LIMIT", []
        if (self.charge if which == "CHARGE" else self.discharge) or which in self.pending:
            return True, "ALREADY", []
        self.req[which] = 1
        self.relay_off_due = None
        settle = int(round(pv["relay_settle_s"] * 1e6))
        if not self.relay:
            self.relay = True
            self._ev(t_us, "RELAY_ON", 0, 1, 1, "HOST", out)
            if settle > 0:
                self.pending[which] = t_us + settle
                self._update_active(t_us, out)
                return True, "PENDING", []
        self._power_on_now(t_us, which, out)
        self._update_active(t_us, out)
        return True, "NONE", []

    def _cmd_cell(self, t_us: int, kind: str, cell_id: int, value: int, out: list):
        pv = self.pv
        if not 1 <= cell_id <= 4:
            return False, "BAD_ARGS", []
        if kind == "HEAT":
            if not 0 <= value <= 255:
                return False, "BAD_ARGS", []
        elif value not in (0, 1):
            return False, "BAD_ARGS", []
        i = cell_id - 1
        arr = {"ESR": self.esr, "LEAK": self.leak, "HEAT": self.heat}[kind]
        if value == 0:
            self.req[kind][i] = 0
            stopped = self._stop_cell(t_us, kind, i, "HOST", out)
            self._update_active(t_us, out)
            return True, "NONE" if stopped else "ALREADY", []
        if self.state == "TRIPPED":
            return False, "TRIPPED", []
        if not self.armed():
            return False, "NOT_ARMED", []
        gate = {"ESR": self.gates.esr, "LEAK": self.gates.leak, "HEAT": self.gates.heat}[kind]
        if not gate:
            return False, "HARDWARE_LOCKED", []
        if self.meas_invalid():
            return False, "MEAS_INVALID", []
        if self.ntc_fault():
            return False, "TEMP_INVALID", []
        limit = {"ESR": pv["max_esr_concurrent"], "LEAK": pv["max_leak_concurrent"],
                 "HEAT": pv["max_heat_concurrent"]}[kind]
        active = sum(1 for x in arr if x)
        if kind == "HEAT":
            if self.meas["tcodes"][i] != TQ_VALID:
                return False, "TEMP_INVALID", []
            if value > pv["heater_max_pwm"]:
                return False, "CONCURRENCY", []
            if self.meas["temps"][i] >= pv["heat_soft_off_c"]:
                return False, "LIMIT", []
            if arr[i] == value:
                return True, "ALREADY", []
            if arr[i] == 0 and active >= limit:
                return False, "CONCURRENCY", []
            code = "HEAT_SET" if arr[i] else "HEAT_START"
            if not arr[i]:
                self.t_start[("HEAT", i)] = t_us        # a PWM change does not extend the time limit
            arr[i] = value
            self.req["HEAT"][i] = value
            self._ev(t_us, code, cell_id, value, value, "HOST", out)
            self._update_active(t_us, out)
            return True, "NONE", []
        if arr[i]:
            return True, "ALREADY", []
        if active >= limit:
            return False, "CONCURRENCY", []
        arr[i] = True
        self.req[kind][i] = 1
        self.t_start[(kind, i)] = t_us
        self._ev(t_us, f"{kind}_START", cell_id, 1, 1, "HOST", out)
        self._update_active(t_us, out)
        return True, "NONE", []
