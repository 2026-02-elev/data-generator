# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Pi-side edge collector: virtual UART frames + INA219 samples -> normalized_sample_v1.

Only information the Pi actually has is used: CRC-checked CGT/CGS/CGD frames,
its own INA219 polls and its own command history.  Missing telemetry slots are
emitted as ``record_status=MISSING_TELEMETRY`` with null measurements (never
zero-filled).  INA219 samples are joined only if they were taken before the
Nano sample time (no future samples).
"""
from __future__ import annotations

import bisect
from collections import deque
from datetime import datetime, timedelta, timezone

from . import GENERATOR_VERSION, PROTOCOL_VERSION
from . import protocol as P
from .sensors import TQ_NAMES

SCHEMA_VERSION = "normalized_sample_v1"


def utc_iso(epoch: datetime, t_s: float) -> str:
    t = epoch + timedelta(microseconds=int(round(t_s * 1e6)))
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def utc_us(epoch: datetime, t_s: float) -> str:
    """Microsecond RFC3339 (raw evidence logs keep sub-millisecond sample times)."""
    t = epoch + timedelta(microseconds=int(round(t_s * 1e6)))
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_epoch(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


class Timeline:
    """Piecewise-constant history of a value, queried at past times."""

    def __init__(self, initial):
        self.t = [-1]
        self.v = [initial]

    def set(self, t_us: int, value) -> None:
        if value == self.v[-1]:
            return
        if t_us == self.t[-1]:
            self.v[-1] = value
        else:
            self.t.append(t_us)
            self.v.append(value)

    def at(self, t_us: int):
        return self.v[bisect.bisect_right(self.t, t_us) - 1]

    def changes(self):
        return list(zip(self.t[1:], self.v[1:]))


def fault_object(active: list[dict]) -> dict | None:
    """Schema object: primary fault + full list (null when nothing is active)."""
    if not active:
        return None
    first = active[0]
    return {"type": first["type"], "cell_id": first["cell_id"], "active": True,
            "count": len(active), "faults": active}


class EdgeCollector:
    def __init__(self, meta: dict, pv: dict, writer, epoch: datetime, requested: Timeline, applied: Timeline,
                 baud: int = 115200, power_requested: Timeline | None = None, last_ended: Timeline | None = None):
        self.meta = meta
        self.pv = pv
        self.writer = writer
        self.epoch = epoch
        self.requested = requested
        self.applied = applied
        self.power_requested = power_requested or Timeline({"charge": False, "discharge": False})
        self.last_ended = last_ended or Timeline(None)
        self.baud = baud
        self.asm = P.LineAssembler()
        self.boot_epoch = 0
        self.epoch_offset: float | None = None
        self.last_millis: int | None = None
        self.last_seq: int | None = None
        self.pending: dict | None = None
        self.last_t: float | None = None
        self.last_cgt: dict | None = None
        self.last_cgs: dict | None = None
        self.ina: deque = deque()
        self.counters = {"cgt_valid": 0, "cgt_duplicate": 0, "cgt_seq_gap": 0, "seq_wraps": 0,
                         "frame_format_errors": 0, "records_ok": 0, "records_missing": 0, "cgd_joined": 0,
                         "current_valid": 0, "current_null": 0, "boots_seen": 0}
        self._since = {"crc": 0, "dup": 0, "fmt": 0}

    # ---------------------------------------------------------------- inputs
    def on_ina219(self, t_sampled: float, t_received: float, value, quality: str) -> None:
        self.ina.append((t_sampled, t_received, value, quality))
        while self.ina and self.ina[0][0] < t_sampled - 120.0:
            self.ina.popleft()

    def on_line(self, t_rx: float, text: str) -> list[P.Frame]:
        crc0, fmt0 = self.asm.rx_crc_err, self.asm.rx_format_err + self.asm.rx_overflow
        frames = []
        for payload in self.asm.feed(text):
            try:
                frames.append(P.decode_payload(payload))
            except P.ProtocolError:
                self.counters["frame_format_errors"] += 1
                self._since["fmt"] += 1
        self._since["crc"] += self.asm.rx_crc_err - crc0
        self._since["fmt"] += self.asm.rx_format_err + self.asm.rx_overflow - fmt0
        for f in frames:
            self._dispatch(t_rx, f, len(text))
        return frames

    def _dispatch(self, t_rx: float, f: P.Frame, nbytes: int) -> None:
        if f.kind == "CGE" and f.fields["eventCode"] == "BOOT":
            self._new_boot_epoch()
        elif f.kind == "CGT":
            self._on_cgt(t_rx, f.fields, nbytes)
        elif f.kind == "CGS":
            if self.pending is not None and self.pending["cgt"]["seq"] == f.fields["seq"] and "cgs" not in self.pending:
                self.pending["cgs"] = f.fields
            self.last_cgs = f.fields
        elif f.kind == "CGD":
            p = self.pending
            if p is not None and "cgd" not in p and t_rx - p["t_rx"] < 0.19:
                p["cgd"] = f.fields
                self.counters["cgd_joined"] += 1

    def _new_boot_epoch(self) -> None:
        self.flush()
        self.boot_epoch += 1
        self.epoch_offset = None
        self.last_millis = None
        self.last_seq = None
        self.counters["boots_seen"] += 1

    def _on_cgt(self, t_rx: float, f: dict, nbytes: int) -> None:
        if self.last_millis is not None and f["millis"] < self.last_millis:
            self._new_boot_epoch()           # reboot detected although BOOT event was lost
        if self.last_seq is not None and f["seq"] == self.last_seq and f["millis"] == self.last_millis:
            self.counters["cgt_duplicate"] += 1
            self._since["dup"] += 1
            return
        if self.last_seq is not None:
            d = (f["seq"] - self.last_seq) % 65536
            if d != 1:
                self.counters["cgt_seq_gap"] += 1
            if f["seq"] < self.last_seq:
                self.counters["seq_wraps"] += 1
        tx_s = nbytes * 10.0 / self.baud
        off = t_rx - tx_s - f["millis"] / 1000.0
        # running-min offset (causal): refines the still pending record before it is flushed
        self.epoch_offset = off if self.epoch_offset is None else min(self.epoch_offset, off)
        stale_repeat = self.last_millis is not None and f["millis"] == self.last_millis
        self.flush()
        self.last_seq, self.last_millis = f["seq"], f["millis"]
        self.counters["cgt_valid"] += 1
        self.pending = {"cgt": f, "t_rx": t_rx, "epoch": self.boot_epoch}
        if stale_repeat and self.last_t is not None:
            # new telemetry frame but no new 5 Hz sample (loop stall): the slot time follows the 1 Hz cadence
            self.pending["t_hint"] = self.last_t + 1.0
            self.counters["stale_repeats"] = self.counters.get("stale_repeats", 0) + 1

    def _t_est(self, p: dict) -> float:
        if "t_hint" in p:
            return round(p["t_hint"], 3)
        t = max(0.0, round(p["cgt"]["millis"] / 1000.0 + self.epoch_offset, 3))
        if self.last_t is not None and t <= self.last_t:
            t = round(self.last_t + 0.001, 3)
        return t

    # ---------------------------------------------------------------- output
    def tick(self, t_now: float) -> None:
        if self.pending is not None and t_now >= self.pending["t_rx"] + 0.6:
            self.flush()

    def flush(self) -> None:
        if self.pending is None:
            return
        p, self.pending = self.pending, None
        p["t_est"] = self._t_est(p)
        self._fill_gap(p["t_est"])
        self._emit(p)

    def close(self, t_end: float) -> None:
        self.flush()
        self._fill_gap(t_end + 1e-6, trailing=True)

    def _fill_gap(self, t_next: float, trailing: bool = False) -> None:
        if self.last_t is None:
            if trailing:
                return
            n = int(round(t_next / 1.0))          # telemetry missing from the start of the run
            start = t_next - n * 1.0
            for k in range(n):
                t = round(start + k * 1.0, 3)
                if t >= 0:  # never a slot before the run started (same rule as the measured collector)
                    self._emit_missing(t)
            return
        gap = t_next - self.last_t
        n = int(gap // 1.0 + 1e-9) if trailing else int(round(gap / 1.0)) - 1
        base = self.last_t
        for k in range(1, n + 1):
            self._emit_missing(round(base + k * 1.0, 3))

    def _current_for(self, t_sample: float, t_avail: float) -> tuple:
        """Latest INA219 sample taken before the Nano sample AND already received when the Pi merges."""
        if not self.pv["ina219_present"]:
            return None, "INA219_UNAVAILABLE", None, None  # no sensor: the Pi never reads one
        guard = self.pv["time_guard_s"]
        best = None
        for s in reversed(self.ina):
            if s[0] <= t_sample - guard and s[1] <= t_avail:
                best = s
                break
        if best is None:
            q = "INA219_UNAVAILABLE" if not self.pv["ina219_present"] else "MISSING"
            return None, q, None, None
        t_s, _t_r, val, q = best
        age = t_sample - t_s
        if q == "VALID" and age > self.pv["ina219_max_age_s"]:
            return None, "MISSING", utc_iso(self.epoch, t_s), round(age, 3)
        if q != "VALID":
            return None, q, utc_iso(self.epoch, t_s), round(age, 3)
        return round(val * self.pv["ina219_sign_correction"], 6), "VALID", utc_iso(self.epoch, t_s), round(age, 3)

    def _base(self, t: float, t_avail: float) -> dict:
        t_us = int(round(t * 1e6))
        rec = {"schema_version": SCHEMA_VERSION, "source": "synthetic"}
        rec.update({k: self.meta[k] for k in ("device_id", "pack_id", "run_id", "scenario_id")})
        rec["timestamp_utc"] = utc_iso(self.epoch, t)
        rec["t_sim_s"] = t
        rec["fault_requested"] = fault_object(self.requested.at(t_us))
        rec["power_requested"] = dict(self.power_requested.at(t_us))
        rec["fault_request_last_ended"] = self.last_ended.at(t_us)
        rec["fault_modeled_applied"] = fault_object(self.applied.at(t_us))
        rec["fault_physical_observed"] = None        # no physical feedback exists; never inferred
        cur, cq, ina_t, age = self._current_for(t, t_avail)
        rec["pack_current_a"] = cur
        rec["current_quality"] = cq
        rec["ina219_sampled_utc"] = ina_t
        rec["current_age_s"] = age
        self.counters["current_valid" if cq == "VALID" else "current_null"] += 1
        return rec

    def _tail(self, rec: dict) -> dict:
        rec.update({"physical_fault_verified": False, "physical_harness_verified": False, "calibration_id": None,
                    "generator_version": GENERATOR_VERSION, "seed": self.meta["seed"],
                    "config_hash": self.meta["config_hash"], "scenario_domain": self.meta["scenario_domain"],
                    "hardware_operable": self.meta["hardware_operable"], "protocol_version": PROTOCOL_VERSION,
                    "transport": {"crc_errors_since_last": self._since["crc"],
                                  "duplicates_since_last": self._since["dup"],
                                  "format_errors_since_last": self._since["fmt"]}})
        self._since = {"crc": 0, "dup": 0, "fmt": 0}
        return rec

    def _command_fields(self, cgt: dict | None, cgs: dict | None, src: str) -> dict:
        if cgt is None:
            return {"charge_commanded": False, "discharge_commanded": False, "pack_relay_commanded": False,
                    "pack_relay_commanded_known": False,
                    "command_state_source": "UNKNOWN", "esr_command_mask": 0, "leak_command_mask": 0,
                    "heater_pwm_command": [0, 0, 0, 0], "trip_reason": "NONE", "trip_code": 0,
                    "controller_state": "UNKNOWN", "controller_locks": None,
                    "fault_commanded": None}
        return {"charge_commanded": bool(cgt["charge"]), "discharge_commanded": bool(cgt["discharge"]),
                "pack_relay_commanded": bool(cgs["relay"]) if cgs else False,
                "pack_relay_commanded_known": cgs is not None,
                "controller_locks": P.lock_names(cgs["lockMask"]) if cgs else None,
                "fault_commanded": {"esr_mask": cgt["esrMask"], "leak_mask": cgt["leakMask"],
                                    "heat": [cgt["heat1"], cgt["heat2"], cgt["heat3"], cgt["heat4"]]},
                "command_state_source": src, "esr_command_mask": cgt["esrMask"], "leak_command_mask": cgt["leakMask"],
                "heater_pwm_command": [cgt["heat1"], cgt["heat2"], cgt["heat3"], cgt["heat4"]],
                "trip_reason": P.TRIP_NAMES[cgt["trip"]] if cgt["trip"] < len(P.TRIP_NAMES) else str(cgt["trip"]),
                "trip_code": cgt["trip"], "controller_state": cgs["state"] if cgs else "UNKNOWN"}

    def _emit(self, p: dict) -> None:
        f = p["cgt"]
        t = p["t_est"]
        rec = self._base(t, p["t_rx"])
        rec.update({"record_status": "OK", "nano_boot_epoch": p["epoch"], "nano_millis": f["millis"],
                    "telemetry_seq": f["seq"], "pi_received_utc": utc_iso(self.epoch, p["t_rx"])})
        cells = [None if f[f"v{k}_mV"] == P.SENTINEL else f[f"v{k}_mV"] / 1000.0 for k in range(1, 5)]
        taps, acc = [], 0.0
        for c in cells:
            if c is None or acc is None:
                acc = None
                taps.append(None)
            else:
                acc = round(acc + c, 3)
                taps.append(acc)
        codes = [P.temp_quality_code(f["tempQualityMask"], k) for k in range(1, 5)]
        temps = [None if (codes[k - 1] != 0 or f[f"t{k}_cC"] == P.SENTINEL) else f[f"t{k}_cC"] / 100.0
                 for k in range(1, 5)]
        rec["cell_voltage_v"] = cells
        rec["cumulative_tap_voltage_v"] = taps
        rec["cell_temperature_c"] = temps
        rec["temperature_quality"] = [TQ_NAMES[c] for c in codes]
        cgd = p.get("cgd")
        rec["nano_adc_tap_raw"] = [cgd[f"rawA{k}"] for k in range(4)] if cgd else [None] * 4
        rec["nano_adc_ntc_raw"] = [cgd[f"rawA{k}"] for k in range(4, 8)] if cgd else [None] * 4
        cgs = p.get("cgs")
        src = "CGT+CGS" if cgs else "CGT+LAST_KNOWN_CGS"
        rec.update(self._command_fields(f, cgs or self.last_cgs, src))
        rec["voltage_quality"] = P.voltage_quality_name(f["voltageQuality"])
        rec["voltage_quality_bits"] = f["voltageQuality"]
        rec["temperature_quality_mask"] = f["tempQualityMask"]
        self.writer.write(self._tail(rec))
        self.last_t = t
        self.last_cgt = f
        self.last_cgs = cgs or self.last_cgs
        self.counters["records_ok"] += 1

    def _emit_missing(self, t: float) -> None:
        rec = self._base(t, t + 0.05)
        rec.update({"record_status": "MISSING_TELEMETRY", "nano_boot_epoch": self.boot_epoch, "nano_millis": None,
                    "telemetry_seq": None, "pi_received_utc": None,
                    "cell_voltage_v": [None] * 4, "cumulative_tap_voltage_v": [None] * 4,
                    "cell_temperature_c": [None] * 4, "temperature_quality": ["MISSING"] * 4,
                    "nano_adc_tap_raw": [None] * 4, "nano_adc_ntc_raw": [None] * 4})
        rec.update(self._command_fields(self.last_cgt, self.last_cgs, "LAST_KNOWN"))
        rec["voltage_quality"] = "MISSING"
        rec["voltage_quality_bits"] = None
        rec["temperature_quality_mask"] = None
        self.writer.write(self._tail(rec))
        self.last_t = t
        self.counters["records_missing"] += 1
