# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Discrete-event engine: physics integration split at exact event times,
5 Hz Nano sampling, 1 Hz CGT telemetry, virtual UART links, Pi host + INA219.

Time is kept in integer microseconds to avoid float drift.  Event priority at
identical timestamps (lower first): truth record, Nano sample, INA219 poll,
virtual-hardware apply, Pi->Nano delivery, Nano->Pi delivery, scenario action,
host timers, Nano boot.  Measurements at time t therefore see the plant state
just before any switching scheduled for t.
"""
from __future__ import annotations

import heapq
import json
import platform
import sys
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import FIRMWARE_EMULATED, GENERATOR_VERSION, PROTOCOL_VERSION
from . import protocol as P
from .controller import Gates, VirtualNano
from .electrical import Plant, anchors
from .export import JsonlWriter, NullWriter, TextWriter, dumps
from .normalize import EdgeCollector, Timeline, parse_epoch, utc_iso, utc_us
from .scenario import RunSpec, rng_for
from .sensors import TQ_VALID, Ina219Model, NanoAdcFrontEnd
from .state import I2cFaultState, LinkFaults, SensorFaultState
from .topology import mapping_table

PRIO = {"truth": 0, "sample": 1, "ina": 2, "apply": 3, "timer": 4, "to_nano": 5, "to_pi": 6, "action": 7, "host": 8,
        "boot": 9}
def _int_or_str(v):
    """Command arguments as numbers (same JSON type as REQUESTED / the measured collector)."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return v


FAULT_ORDER = {"ESR": 0, "LEAK": 1, "HEAT": 2, "SENSOR": 3, "UART": 4, "I2C": 5}
US = 1_000_000


def _r(x, n=9):
    if isinstance(x, list):
        return [_r(v, n) for v in x]
    if isinstance(x, float):
        return round(x, n)
    return x


class UartLink:
    """One direction of the 115200 8N1 line with optional transport faults."""

    def __init__(self, name: str, baud: int, rng: np.random.Generator, jitter_s: float):
        self.name = name
        self.baud = baud
        self.rng = rng
        self.jitter_us = jitter_s * US
        self.busy = 0
        self.last_rx = 0
        self.faults = LinkFaults()
        self.stats = {"frames_sent": 0, "bytes_sent": 0, "dropped": 0, "dropped_disconnected": 0, "corrupted": 0,
                      "duplicated": 0, "max_frame_bytes": 0}

    def send(self, t_us: int, payload: str) -> list[tuple[int, str]]:
        line = P.build_frame(payload)
        n = len(line)
        dur = int(round(n * 10 * US / self.baud))
        start = max(t_us, self.busy)
        end = start + dur
        self.busy = end
        self.stats["frames_sent"] += 1
        self.stats["bytes_sent"] += n
        self.stats["max_frame_bytes"] = max(self.stats["max_frame_bytes"], n)
        u = self.rng.random(5)                       # fixed number of draws per frame
        f = self.faults
        if f.down:
            self.stats["dropped_disconnected"] += 1
            return []
        if u[0] < f.drop:
            self.stats["dropped"] += 1
            return []
        text = line
        if u[1] < f.crc_corrupt:
            text = corrupt_line(line, float(u[2]))
            self.stats["corrupted"] += 1
        rx = max(end + int(round(u[3] * self.jitter_us)), self.last_rx + 1)
        self.last_rx = rx
        out = [(rx, text)]
        if u[4] < f.duplicate:
            rx2 = rx + dur
            self.last_rx = rx2
            self.busy = max(self.busy, rx2)
            out.append((rx2, text))
            self.stats["duplicated"] += 1
        return out


def corrupt_line(line: str, u: float) -> str:
    """Replace one payload character with a different printable one (CRC must fail)."""
    star = line.rfind("*")
    pos = 1 + int(u * (star - 1)) if star > 1 else 1
    pos = min(pos, star - 1)
    c = line[pos]
    k = 1 + int(u * 1e6) % 90
    new = chr((ord(c) - 0x20 + k) % 95 + 0x20)
    while new in "$*" or new == c:
        new = chr((ord(new) - 0x20 + 1) % 95 + 0x20)
    return line[:pos] + new + line[pos + 1:]


class ObsStats:
    """Writer wrapper accumulating observation quality statistics."""

    def __init__(self, inner):
        self.inner = inner
        self.n = 0
        self.c = {"voltage_quality": {}, "temperature_quality": {}, "current_quality": {}, "record_status": {},
                  "label_requested_not_applied": 0, "label_applied_not_requested": 0}
        self.prev_t = None
        self.non_monotonic = 0

    def write(self, rec: dict) -> None:
        self.n += 1
        for key in ("voltage_quality", "current_quality", "record_status"):
            d = self.c[key]
            d[rec[key]] = d.get(rec[key], 0) + 1
        for q in rec["temperature_quality"]:
            d = self.c["temperature_quality"]
            d[q] = d.get(q, 0) + 1
        req = {(f["type"], f["cell_id"]) for f in (rec["fault_requested"] or {}).get("faults", [])
               if f["type"] in ("ESR", "LEAK", "HEAT")}
        app = {(f["type"], f["cell_id"]) for f in (rec["fault_modeled_applied"] or {}).get("faults", [])
               if f["type"] in ("ESR", "LEAK", "HEAT")}
        if req - app:
            self.c["label_requested_not_applied"] += 1
        if app - req:
            self.c["label_applied_not_requested"] += 1
        if self.prev_t is not None and rec["t_sim_s"] <= self.prev_t:
            self.non_monotonic += 1
        self.prev_t = rec["t_sim_s"]
        self.inner.write(rec)


class Engine:
    def __init__(self, run: RunSpec, out_dir: Path | None = None, emit_uart: bool | None = None,
                 keep_records: bool = False):
        self.run = run
        pv = dict(run.pv)
        self.pv = pv
        self.dt = run.physics_dt_s
        self.end_us = int(round(run.duration_s * US))
        self.epoch = parse_epoch(run.fixed_epoch_utc)
        self.out_dir = out_dir
        self.emit_uart = run.emit_uart if emit_uart is None else emit_uart
        self.plant = Plant(pv)
        self.gates = Gates.from_flags(run.virtual_model_mapping_assumed, run.heater_override)
        self.nano = VirtualNano(pv, self.gates)
        self.adc = NanoAdcFrontEnd(pv, rng_for(run.run_seed, "adc"))
        self.ina = Ina219Model(pv, rng_for(run.run_seed, "ina219"))
        jit = pv["uart_latency_jitter_s"]
        self.n2p = UartLink("nano_to_pi", pv["uart_baud"], rng_for(run.run_seed, "uart_n2p"), jit)
        self.p2n = UartLink("pi_to_nano", pv["uart_baud"], rng_for(run.run_seed, "uart_p2n"), jit)
        self.sf = SensorFaultState()
        self.i2c = I2cFaultState()
        self.host_silent = False
        self.requested_tl = Timeline([])
        self.applied_tl = Timeline([])
        self.req_faults: dict = {}
        self.req_since: dict = {}
        self.power_req: dict = {}
        self.power_tl = Timeline({"charge": False, "discharge": False})
        self.last_ended_tl = Timeline(None)
        self.inj_faults: dict = {}
        # writers
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            self.truth_w = JsonlWriter(out_dir / "truth.jsonl")
            obs_inner = JsonlWriter(out_dir / "observations.jsonl")
            self.events_w = JsonlWriter(out_dir / "events.jsonl")
            self.uart_w = TextWriter(out_dir / "nano_uart.log") if self.emit_uart else NullWriter()
            self.ina_w = JsonlWriter(out_dir / "ina219_raw.jsonl") if self.emit_uart else NullWriter()
        else:
            self.truth_w, obs_inner, self.events_w, self.uart_w = NullWriter(), NullWriter(), NullWriter(), NullWriter()
            self.ina_w = NullWriter()
            for w in (self.truth_w, obs_inner, self.events_w):
                w.keep = keep_records
        self.obs_inner = obs_inner
        self.obs_w = ObsStats(obs_inner)
        meta = {"device_id": run.device_id, "pack_id": run.pack_id, "run_id": run.run_id,
                "scenario_id": run.scenario_id, "seed": run.run_seed, "config_hash": run.config_hash,
                "scenario_domain": run.domain, "hardware_operable": run.hardware_operable}
        self.collector = EdgeCollector(meta, pv, self.obs_w, self.epoch, self.requested_tl, self.applied_tl,
                                       pv["uart_baud"], power_requested=self.power_tl,
                                       last_ended=self.last_ended_tl)
        self.heap: list = []
        self.counter = 0
        self.t_us = 0
        self.cmd_outputs = self.nano.outputs()
        self.ev_seen = 0
        self.cmd_seen = 0
        self.event_n = 0
        self.sample_chain = 0
        self.host_seq = 0
        self.host_armed = False
        self.host_boots_seen = 0
        self.host_nano_state = "BOOT_SAFE"
        self.timers: set = set()
        self.expect_by_seq: dict = {}
        self.expectation_mismatches: list = []
        self.episodes: dict = {}
        self.onsets: list = []
        self.edges: deque = deque()
        self.truth_pending: deque = deque()
        self.lsb_tap = pv["aref_v"] / 1023.0 * 90.0 / 43.0
        self.last_sample_us = 0
        self.stats = {"nano_samples": 0, "nano_samples_dropped": 0, "telemetry_ticks": 0, "truth_records": 0,
                      "nano_boots": 0, "host_commands": 0, "host_commands_suppressed": 0, "trips": []}
        self.min_v_truth = min(self.plant.v)
        self.last_ok_t = 0.0

    # ------------------------------------------------------------------ infrastructure
    def _push(self, t_us: int, kind: str, payload=None) -> None:
        self.counter += 1
        heapq.heappush(self.heap, (t_us, PRIO[kind], self.counter, kind, payload))

    def _advance(self, t_us: int) -> None:
        if t_us > self.t_us:
            self.plant.advance((t_us - self.t_us) / US, self.dt)
            self.t_us = t_us
            self.min_v_truth = min(self.min_v_truth, min(self.plant.v))

    def _ts(self, t_us: int) -> str:
        return utc_iso(self.epoch, t_us / US)

    def _evidence(self, **kw) -> dict:
        ev = {"generator": "cg_sim", "model": "virtual rig (synthetic)", "physical_harness_verified": False,
              "virtual_model_mapping_assumed": self.run.virtual_model_mapping_assumed}
        ev.update(kw)
        return ev

    def _fevent(self, t_us, etype, ftype, cell=None, req=None, cmd=None, app=None, dur=None, **evidence) -> None:
        self.event_n += 1
        self.events_w.write({
            "schema_version": "fault_event_v1", "source": "synthetic", "run_id": self.run.run_id,
            "scenario_id": self.run.scenario_id, "event_id": f"{self.run.run_id}-e{self.event_n:05d}",
            "event_type": etype, "fault_type": ftype, "cell_id": cell, "timestamp_utc": self._ts(t_us),
            "t_sim_s": round(t_us / US, 6), "requested_value": req, "commanded_value": cmd, "applied_value": app,
            "duration_s": None if dur is None else round(dur, 6), "physical_fault_verified": False,
            "scenario_domain": self.run.domain, "evidence": self._evidence(**evidence)})

    # ------------------------------------------------------------------ fault bookkeeping
    def _fault_list(self, d: dict) -> list:
        items = sorted(d.items(), key=lambda kv: (FAULT_ORDER[kv[0][0]], kv[0][1] or 0, str(kv[0][2:])))
        return [dict(v) for _, v in items]

    def _set_requested(self, t_us: int, key: tuple, value: dict | None, reason: str = "HOST") -> None:
        if value is None:
            if key in self.req_faults:
                self._ended(t_us, key[0], key[1], reason, self.req_since.pop(key, t_us))
            self.req_faults.pop(key, None)
        else:
            if key not in self.req_faults:
                self.req_since[key] = t_us
            self.req_faults[key] = value
        self.requested_tl.set(t_us, self._fault_list(self.req_faults))

    def _ended(self, t_us: int, typ: str, cell, reason: str, since_us: int) -> None:
        self.last_ended_tl.set(t_us, {"type": typ, "cell_id": cell, "reason": reason,
                                      "requested_since_utc": self._ts(since_us), "ended_utc": self._ts(t_us)})

    def _set_power_requested(self, t_us: int, which: str, on: bool, reason: str = "HOST") -> None:
        if on:
            self.power_req.setdefault(which, t_us)
        elif which in self.power_req:
            self._ended(t_us, which.upper(), None, reason, self.power_req.pop(which))
        self.power_tl.set(t_us, {"charge": "charge" in self.power_req, "discharge": "discharge" in self.power_req})

    def _end_all_requests(self, t_us: int, reason: str) -> None:
        for key in [k for k in self.req_faults if k[0] in ("ESR", "LEAK", "HEAT")]:
            self._set_requested(t_us, key, None, reason)
        for which in list(self.power_req):
            self._set_power_requested(t_us, which, False, reason)

    def _refresh_applied(self, t_us: int) -> None:
        a = self.plant.applied
        d = dict(self.inj_faults)
        for i in range(4):
            if a.esr_inserted[i]:
                d[("ESR", i + 1)] = {"type": "ESR", "cell_id": i + 1, "active": True, "value": 1}
            if a.leak_conducting[i]:
                d[("LEAK", i + 1)] = {"type": "LEAK", "cell_id": i + 1, "active": True, "value": 1}
            if a.heater_pwm[i]:
                d[("HEAT", i + 1)] = {"type": "HEAT", "cell_id": i + 1, "active": True, "value": a.heater_pwm[i]}
        self.applied_tl.set(t_us, self._fault_list(d))

    def _edge(self, t_us: int) -> None:
        self.edges.append(t_us)

    # ------------------------------------------------------------------ transmission
    def _nano_tx(self, t_us: int, payloads: list[str]) -> None:
        for p in payloads:
            for rx, text in self.n2p.send(t_us, p):
                self._push(rx, "to_pi", text)

    def _host_send(self, t_us: int, cmd: str, *args, expect: str | None = None) -> int | None:
        if self.host_silent:
            self.stats["host_commands_suppressed"] += 1
            return None
        self.host_seq = (self.host_seq + 1) & 0xFFFF
        seq = self.host_seq
        if cmd in ("SYNC", "OFF", "TRIP"):
            # these switch every output off on the Nano: no host request stays in effect
            # (also for the automatic start-up / re-sync SYNCs, like the real collector)
            self._end_all_requests(t_us, cmd)
        payload = P.cgc(seq, cmd, *args)
        self.uart_w.write(f"{t_us / US:.6f} P>N {P.build_frame(payload).rstrip()}")
        self.stats["host_commands"] += 1
        if expect:
            self.expect_by_seq[seq] = (expect, cmd, list(args), t_us)
        for rx, text in self.p2n.send(t_us, payload):
            self._push(rx, "to_nano", text)
        return seq

    # ------------------------------------------------------------------ outputs -> virtual hardware
    def _sync_outputs(self, t_us: int) -> None:
        due = self.nano.next_due()
        if due is not None and max(due, t_us) not in self.timers:
            self.timers.add(max(due, t_us))
            self._push(max(due, t_us), "timer")
        self._consume_nano_events()
        new = self.nano.outputs()
        old = self.cmd_outputs
        if new == old:
            return
        pv = self.pv
        if new[0] != old[0]:
            self._push(t_us + int(pv["mos_delay_s"] * US), "apply", ("charge", None, new[0]))
        if new[1] != old[1]:
            self._push(t_us + int(pv["mos_delay_s"] * US), "apply", ("discharge", None, new[1]))
        if new[2] != old[2]:
            self._push(t_us + int(pv["pack_relay_delay_s"] * US), "apply", ("relay", None, new[2]))
        for i in range(4):
            if new[3][i] != old[3][i]:
                self._push(t_us + int(pv["esr_relay_delay_s"] * US), "apply", ("esr", i, new[3][i]))
            if new[4][i] != old[4][i]:
                self._push(t_us + int(pv["opto_delay_s"] * US), "apply", ("leak", i, new[4][i]))
            if new[5][i] != old[5][i]:
                self._push(t_us + int(pv["heater_command_lag_s"] * US), "apply", ("heat", i, new[5][i]))
        self.cmd_outputs = new

    def _consume_nano_events(self) -> None:
        evs = self.nano.events
        while self.ev_seen < len(evs):
            e = evs[self.ev_seen]
            self.ev_seen += 1
            code, t = e["code"], e["t_us"]
            cge = {"cge_event_seq": e["event_seq"], "nano_millis": e["millis"], "cge_code": code, "reason": e["reason"]}
            if code in ("ESR_START", "LEAK_START", "HEAT_START", "HEAT_SET", "ESR_STOP", "LEAK_STOP", "HEAT_STOP"):
                kind = code.split("_")[0]
                cell = e["cell_id"]
                note = None
                if kind == "ESR" and self.pv["esr_relay_stuck"][cell - 1] != "none":
                    note = f"virtual RLY1 stuck {self.pv['esr_relay_stuck'][cell - 1]}"
                if kind == "LEAK" and self.pv["opto_fail_open"][cell - 1]:
                    note = "virtual PC817 fail-open"
                self._fevent(t, "COMMANDED", kind, cell, req=e["requested"], cmd=e["commanded"], cge=cge,
                             modeled_response=note)
                ep = self.episodes.get((kind, cell))
                if ep is not None and e["commanded"] and ep.get("commanded_t") is None:
                    ep["commanded_t"] = t / US
            elif code in ("CHARGE_START", "CHARGE_STOP", "DISCHARGE_START", "DISCHARGE_STOP", "RELAY_ON",
                          "RELAY_OFF", "ARM", "DISARM"):
                self._fevent(t, "COMMANDED", "NONE", None, req=e["requested"], cmd=e["commanded"], cge=cge)
            elif code == "TRIP":
                self._fevent(t, "TRIPPED", "NONE", None, cge=cge, trip=e["reason"])
                self.stats["trips"].append({"t_sim_s": round(t / US, 6), "trip": e["reason"]})
            elif code == "RESET":
                self._fevent(t, "RESET", "NONE", None, req=1, cmd=1, cge=cge)
            elif code == "BOOT":
                self._fevent(t, "BOOT", "NONE", None, cge=cge)
        log = self.nano.cmd_log
        while self.cmd_seen < len(log):
            c = log[self.cmd_seen]
            self.cmd_seen += 1
            exp = self.expect_by_seq.pop(c["seq"], None) if not c["duplicate"] else None
            if exp is not None:
                got = "ACCEPTED" if c["ok"] else "REJECTED"
                if got != exp[0]:
                    self.expectation_mismatches.append({"t_sim_s": round(c["t_us"] / US, 6), "cmd": c["cmd"],
                                                        "args": c["args"], "expected": exp[0],
                                                        "response": c["response"]})
            if not c["ok"] and not c["duplicate"] and c["cmd"] in ("ESR", "LEAK", "HEAT", "CHARGE", "DISCHARGE",
                                                                    "ARM"):
                ftype = c["cmd"] if c["cmd"] in ("ESR", "LEAK", "HEAT") else "NONE"
                cell = int(c["args"][0]) if ftype != "NONE" and c["args"][0].isdigit() else None
                self._fevent(c["t_us"], "FAULT_REJECTED", ftype, cell if cell and 1 <= cell <= 4 else None,
                             req=_int_or_str(c["args"][-1]) if c["args"] else None, cga=c["response"],
                             command=c["cmd"])
                why = "REJECTED_" + c["response"].split(",")[-1]
                if ftype != "NONE" and cell and 1 <= cell <= 4 and c["args"][-1] != "0":
                    self._set_requested(c["t_us"], (ftype, cell), None, why)
                elif c["cmd"] in ("CHARGE", "DISCHARGE") and c["args"] == ["1"]:
                    self._set_power_requested(c["t_us"], c["cmd"].lower(), False, why)
        # consumed: drop them so week-long runs keep constant memory
        del evs[:]
        del log[:]
        self.ev_seen = self.cmd_seen = 0

    def _apply(self, t_us: int, payload) -> None:
        ch, i, value = payload
        a = self.plant.applied
        pv = self.pv
        if ch == "charge":
            a.charge_mos = value
        elif ch == "discharge":
            a.discharge_mos = value
        elif ch == "relay":
            a.pack_relay = value
        elif ch == "esr":
            stuck = pv["esr_relay_stuck"][i]
            if stuck == "open":
                value = False
            elif stuck == "closed" and a.esr_inserted[i]:
                value = True
            if a.esr_inserted[i] != value:
                a.esr_inserted[i] = value
                self._fault_edge(t_us, "ESR", i + 1, 1 if value else 0)
        elif ch == "leak":
            if pv["opto_fail_open"][i]:
                value = False
            if a.leak_conducting[i] != value:
                a.leak_conducting[i] = value
                self._fault_edge(t_us, "LEAK", i + 1, 1 if value else 0)
        elif ch == "heat":
            if a.heater_pwm[i] != value:
                a.heater_pwm[i] = value
                self._fault_edge(t_us, "HEAT", i + 1, value)
        self.plant.refresh_inputs()
        self._refresh_applied(t_us)

    def _fault_edge(self, t_us: int, kind: str, cell: int, value: int) -> None:
        self._edge(t_us)
        key = (kind, cell)
        ep = self.episodes.get(key)
        model = {"esr_relay_delay_s": self.pv["esr_relay_delay_s"], "opto_delay_s": self.pv["opto_delay_s"],
                 "g_opto": self.pv["g_opto"][cell - 1], "opto_model": self.pv["opto_model"],
                 "injected_esr_ohm": self.pv["injected_esr_ohm"][cell - 1],
                 "leakage_fault_resistance_ohm": self.pv["leakage_fault_resistance_ohm"][cell - 1],
                 "heater_resistance_ohm": self.pv["heater_resistance_ohm"]}
        if value:
            self._fevent(t_us, "APPLIED", kind, cell, app=value, model_parameters=model,
                         note="modeled_applied in the virtual rig; not a physical verification")
            if ep is None:
                ep = {"type": kind, "cell_id": cell, "requested_t": None, "commanded_t": None}
                self.episodes[key] = ep
            if ep.get("applied_t") is None:
                ep["applied_t"] = t_us / US
                ep["observable_t"] = None
                ep["leak_dv"] = 0.0
                ep["t_ntc0"] = self.plant.ntc_temps[cell - 1]
        else:
            dur = (t_us / US - ep["applied_t"]) if ep and ep.get("applied_t") is not None else None
            self._fevent(t_us, "RELEASED", kind, cell, app=0, dur=dur, model_parameters=model)
            if ep is not None:
                ep["released_t"] = t_us / US
                self.onsets.append(self._onset_record(ep))
                self.episodes.pop(key, None)

    @staticmethod
    def _onset_record(ep: dict) -> dict:
        def d(a, b):
            return None if ep.get(a) is None or ep.get(b) is None else round(ep[b] - ep[a], 6)
        return {"type": ep["type"], "cell_id": ep["cell_id"], "requested_t": ep.get("requested_t"),
                "commanded_t": ep.get("commanded_t"), "applied_t": ep.get("applied_t"),
                "observable_t": ep.get("observable_t"), "released_t": ep.get("released_t"),
                "requested_to_applied_s": d("requested_t", "applied_t"),
                "applied_to_observable_s": d("applied_t", "observable_t")}

    def _observability(self, t_us: int) -> None:
        if not self.episodes:
            return
        dt = (t_us - self.last_sample_us) / US
        i_series = self.plant.series_current()
        for (kind, cell), ep in self.episodes.items():
            if ep.get("applied_t") is None or ep.get("observable_t") is not None:
                continue
            k = cell - 1
            hit, why = False, ""
            if kind == "ESR":
                dv = abs(i_series) * self.pv["injected_esr_ohm"][k]
                hit, why = dv >= 2 * self.lsb_tap, f"|I|*R1={dv:.4f}V >= 2 tap LSB"
            elif kind == "LEAK":
                ix = self.plant.leak_current(k, self.plant.v[k])
                ep["leak_dv"] += ix * dt / self.pv["capacitance_f"][k]
                hit, why = ep["leak_dv"] >= 2 * self.lsb_tap, "cumulative extra discharge >= 2 tap LSB"
            elif kind == "HEAT":
                m = self.nano.meas
                rise = self.plant.ntc_temps[k] - ep["t_ntc0"]
                hit = m is not None and m["tcodes"][k] == TQ_VALID and rise >= 0.5
                why = "NTC VALID and rise >= 0.5 C"
            if hit:
                ep["observable_t"] = t_us / US
                self._fevent(t_us, "OBSERVABLE", kind, cell, app=1, criterion=why,
                             note="model-based detectability heuristic; detection is not guaranteed")

    # ------------------------------------------------------------------ handlers
    def _on_truth(self, t_us: int) -> None:
        snap = self.plant.snapshot()
        a = self.plant.applied
        sens_mask = self.sf.active_cells()
        transport = self.n2p.faults.any_active() or self.p2n.faults.any_active() or self.host_silent
        i2c = self.i2c.any_active()
        fault_types = [n for n, m in (("ESR", a.esr_mask()), ("LEAK", a.leak_mask()), ("HEAT", a.heat_mask())) if m]
        if len(fault_types) > 1:
            cls = "multi_fault"
        elif fault_types:
            cls = fault_types[0]
        elif self.sf.any_active():
            cls = "sensor_fault"
        elif transport:
            cls = "transport_fault"
        elif i2c:
            cls = "i2c_fault"
        else:
            cls = "normal"
        rec = {"schema_version": "truth_record_v1", "source": "synthetic", "run_id": self.run.run_id,
               "scenario_id": self.run.scenario_id, "t_sim_s": round(t_us / US, 6), "timestamp_utc": self._ts(t_us)}
        rec.update({k: _r(v, 9 if k.startswith("i_") else 6) for k, v in snap.items()})
        rec["modeled_switch_state"] = a.as_dict()
        rec["sensor_fault_state"] = {"ntc": list(self.sf.ntc), "adc_stuck": {str(k): v for k, v in
                                                                          sorted(self.sf.adc_stuck.items())},
                                     "adc_noise_mult": {str(k): v for k, v in sorted(self.sf.adc_noise_mult.items())},
                                     "aref_actual_v": round(self.adc.aref_actual, 6),
                                     "tap_open": sorted(self.sf.tap_open),
                                     "sample_drop": self.sf.sample_drop}
        rec["nano_up"] = self.nano.up
        rec["virtual_controller_state"] = self.nano.state
        rec.update({"target_esr_mask": a.esr_mask(), "target_leak_mask": a.leak_mask(),
                    "target_heat_mask": a.heat_mask(), "target_heater_pwm": list(a.heater_pwm),
                    "target_sensor_fault_cell_mask": sens_mask, "target_sensor_fault": self.sf.any_active(),
                    "target_transport_fault": transport, "target_i2c_fault": i2c, "target_class": cls,
                    "label_ambiguous": False})
        self.truth_pending.append(rec)
        self.stats["truth_records"] += 1
        self._flush_truth(t_us)
        nxt = t_us + int(round(self.run.truth_period_s * US))
        if nxt <= self.end_us:
            self._push(nxt, "truth")

    def _flush_truth(self, t_now_us: int | None) -> None:
        win = int(round(self.run.label_window_s * US))
        while self.truth_pending:
            rec = self.truth_pending[0]
            t = int(round(rec["t_sim_s"] * US))
            if t_now_us is not None and t + win >= t_now_us:
                break
            while self.edges and self.edges[0] < t - win:
                self.edges.popleft()
            rec["label_ambiguous"] = any(abs(e - t) <= win for e in self.edges)
            self.truth_w.write(self.truth_pending.popleft())

    def _on_sample(self, t_us: int, payload) -> None:
        chain, j = payload
        if chain != self.sample_chain or not self.nano.up:
            return
        if self.sf.sample_drop:
            adc = None
            self.stats["nano_samples_dropped"] += 1
        else:
            adc = self.adc.sample(self.plant.tap_voltages(), self.plant.ntc_temps, self.plant.v_supply, self.sf)
            self.stats["nano_samples"] += 1
        frames = self.nano.on_sample(t_us, adc)
        if j % 5 == 0:
            frames += self.nano.telemetry(t_us)
            self.stats["telemetry_ticks"] += 1
        self._nano_tx(t_us, frames)
        self._sync_outputs(t_us)
        self._observability(t_us)
        self.last_sample_us = t_us
        nxt = t_us + int(round(self.run.sample_period_s * US))
        if nxt <= self.end_us:
            self._push(nxt, "sample", (chain, j + 1))

    def _on_ina(self, t_us: int) -> None:
        val, q = self.ina.read(self.plant.series_current(), self.i2c)
        t_avail = t_us / US + self.i2c.delay_s
        self.collector.on_ina219(t_us / US, t_avail, val, q)
        # Pi-side raw evidence, same format as the measured collector's ina219 raw log
        sign = self.pv["ina219_sign_correction"]
        if self.pv["ina219_present"]:  # like the measured collector: no sensor, no INA219 raw log lines
            self.ina_w.write({"schema_version": "ina219_raw_v1", "source": "synthetic",
                              "sampled_utc": utc_us(self.epoch, t_us / US),
                              "available_utc": utc_us(self.epoch, t_avail),
                              "current_a": round(val * sign, 6) if q == "VALID" and val is not None else None,
                              "quality": q, "raw": {"register_current_a": val, "sign_correction": sign}})
        nxt = t_us + int(round(self.pv["ina219_poll_period_s"] * US))
        if nxt <= self.end_us:
            self._push(nxt, "ina")

    def _on_to_nano(self, t_us: int, text: str) -> None:
        frames = self.nano.receive(t_us, text)
        self._nano_tx(t_us, frames)
        self._sync_outputs(t_us)

    def _on_to_pi(self, t_us: int, text: str) -> None:
        self.uart_w.write(f"{t_us / US:.6f} N>P {text.rstrip()}")
        frames = self.collector.on_line(t_us / US, text)
        for f in frames:
            if f.kind == "CGT":
                self.host_armed = bool(f.fields["armed"])
                if self.pv["host_poll_raw"]:
                    self._host_send(t_us, "RAW")
            elif f.kind == "CGS":
                self.host_nano_state = f.fields["state"]
            elif f.kind == "CGE" and f.fields["eventCode"] == "STATE":
                self.host_nano_state = f.fields["reason"]
            elif f.kind == "CGE" and f.fields["eventCode"].endswith("_STOP") and f.fields["reason"] != "HOST":
                self._on_nano_stop_seen(t_us, f.fields)
            elif f.kind == "CGE" and f.fields["eventCode"] == "BOOT":
                self.host_nano_state = "BOOT_SAFE"
                # the power-on BOOT is covered by the host start-up SYNC; later BOOTs mean a Nano reset
                self.host_boots_seen += 1
                if self.host_boots_seen > 1:
                    self._end_all_requests(t_us, "NANO_RESET")  # a reset switched every output off
                if self.host_boots_seen > 1 and self.pv["host_resync_on_reconnect"]:
                    self.host_armed = False
                    self._fevent(t_us, "REQUESTED", "NONE", None, req="SYNC", command="SYNC",
                                 note="automatic re-sync after a Nano reset")
                    self._host_send(t_us, "SYNC")

    def _on_nano_stop_seen(self, t_us: int, f: dict) -> None:
        """A Nano-side stop (TIMEOUT, TRIP, limits ...) ends the host request - but only once the
        Pi has actually received the CGE. A stop whose frame was lost stays unknown to the Pi,
        exactly as on the real rig (fault_requested is a Pi-side observation, not ground truth)."""
        kind = f["eventCode"].split("_")[0]
        t_ev = self.nano.boot_us + int(f["millis"]) * 1000 if self.nano.up else t_us
        t_ev = max(t_ev, self.requested_tl.t[-1], self.power_tl.t[-1], self.last_ended_tl.t[-1])
        if kind in ("ESR", "LEAK", "HEAT"):
            self._set_requested(t_ev, (kind, int(f["cell_id"])), None, f["reason"])
        else:
            self._set_power_requested(t_ev, kind.lower(), False, f["reason"])

    def _on_host_timer(self, t_us: int) -> None:
        if self.host_armed:
            self._host_send(t_us, "PING")
        nxt = t_us + int(round(self.pv["host_ping_period_s"] * US))
        if nxt <= self.end_us:
            self._push(nxt, "host")

    def _on_boot(self, t_us: int, reason: str) -> None:
        self.stats["nano_boots"] += 1
        self._nano_tx(t_us, self.nano.boot(t_us, reason))
        self._sync_outputs(t_us)
        self.sample_chain += 1
        self._push(t_us, "sample", (self.sample_chain, 0))

    # ------------------------------------------------------------------ scenario actions
    def _on_action(self, t_us: int, a: dict) -> None:
        typ = a["type"]
        expect = a.get("expect")
        if typ == "ARM" and self.host_nano_state in ("BOOT_SAFE", "SELF_TEST") and a.get("_waited", 0) < 50:
            # a real Pi waits until the Nano left SELF_TEST before sending ARM (retry every 100 ms, max 5 s)
            if not a.get("_waited"):
                self._fevent(t_us, "REQUESTED", "NONE", None, req=typ, command=typ, note="waiting for SELF_TEST")
            self._push(t_us + 100_000, "action", dict(a, _waited=a.get("_waited", 0) + 1))
            return
        if typ in ("ARM", "OFF", "TRIP", "RESET", "SYNC"):
            if not a.get("_waited"):
                self._fevent(t_us, "REQUESTED", "NONE", None, req=typ, command=typ)
            self._host_send(t_us, typ, expect=expect)
            if typ in ("OFF", "TRIP", "SYNC"):
                self._end_all_requests(t_us, typ)
        elif typ in ("CHARGE", "DISCHARGE"):
            on = 1 if a["enable"] else 0
            self._fevent(t_us, "REQUESTED", "NONE", None, req=on, dur=a.get("duration_s"), command=typ)
            self._set_power_requested(t_us, typ.lower(), bool(on))
            self._host_send(t_us, typ, on, expect=expect)
            if on and a.get("duration_s"):
                self._push(t_us + int(round(a["duration_s"] * US)), "action",
                           {"type": typ, "enable": False, "t_s": (t_us / US) + a["duration_s"], "auto": True})
        elif typ in ("ESR", "LEAK", "HEAT"):
            cell = int(a["cell_id"])
            val = int(a["pwm"]) if typ == "HEAT" else (1 if a["enable"] else 0)
            self._fevent(t_us, "REQUESTED", typ, cell, req=val, dur=a.get("duration_s"))
            key = (typ, cell)
            self._set_requested(t_us, key, {"type": typ, "cell_id": cell, "active": True, "value": val}
                                if val else None)
            if val:
                ep = self.episodes.get(key)
                if ep is None or ep.get("applied_t") is None:
                    self.episodes[key] = {"type": typ, "cell_id": cell, "requested_t": t_us / US, "commanded_t": None}
            self._host_send(t_us, typ, cell, val, expect=expect)
            if val and a.get("duration_s"):
                stop = {"type": typ, "cell_id": cell, "t_s": t_us / US + a["duration_s"], "auto": True}
                stop.update({"pwm": 0} if typ == "HEAT" else {"enable": False})
                self._push(t_us + int(round(a["duration_s"] * US)), "action", stop)
        elif typ == "MCU_RESET":
            reason = a.get("reason", "WATCHDOG")
            self._fevent(t_us, "REQUESTED", "NONE", None, req="MCU_RESET", reason=reason)
            # requests end when the Pi sees the Nano's BOOT frame (see _on_to_pi), not here
            self.nano.power_loss()
            self.sample_chain += 1
            self._sync_outputs(t_us)
            self._push(t_us + int(round(self.pv["boot_delay_s"] * US)), "boot", reason)
        elif typ == "PARAM":
            self._fevent(t_us, "REQUESTED", "NONE", None, req={a["name"]: a["value"]}, param=a["name"])
            if a["name"] == "aref_actual_v":
                self.adc.aref_actual = float(a["value"])
            else:
                self.plant.set_dynamic(a["name"], a["value"])
        else:
            self._inject(t_us, a)

    def _inject(self, t_us: int, a: dict) -> None:
        """Sensor / AREF / UART / I2C faults are injected directly into the model (no Nano command)."""
        typ = a["type"]
        fault = a.get("fault")
        dur = a.get("duration_s")
        cell = a.get("cell_id")
        clear = fault == "CLEAR"
        if typ == "SENSOR_FAULT":
            ftype, sensor = "SENSOR", a["sensor"]
            key = ("SENSOR", cell, sensor)
            if sensor == "ADC":
                self.sf.sample_drop = not clear
            elif sensor == "HARNESS":
                self.sf.tap_open = set() if clear else {0, 1, 2, 3}
            else:
                k = cell - 1
                ch = k + 4 if sensor == "NTC" else k
                if clear:
                    if sensor == "NTC":
                        self.sf.ntc[k] = "OK"
                    else:
                        self.sf.tap_open.discard(k)
                    self.sf.adc_stuck.pop(ch, None)
                    self.sf.adc_noise_mult.pop(ch, None)
                elif sensor == "TAP" and fault == "OPEN":
                    self.sf.tap_open.add(k)
                elif fault in ("OPEN", "SHORT"):
                    self.sf.ntc[k] = fault
                elif fault == "STUCK":
                    self.sf.adc_stuck[ch] = int(a["raw"])
                elif fault == "NOISE":
                    self.sf.adc_noise_mult[ch] = float(a["sigma_mult"])
            detail = {"sensor": sensor, "fault": fault}
        elif typ == "AREF_FAULT":
            ftype, key = "SENSOR", ("SENSOR", None, "AREF")
            if clear:
                self.adc.aref_actual = float(self.pv["aref_actual_v"])
                self.sf.aref_fault = False
            else:
                self.adc.aref_actual = float(a["aref_v"])
                self.sf.aref_fault = True
            detail = {"sensor": "AREF", "fault": fault or "AREF_DEVIATION", "aref_actual_v": self.adc.aref_actual}
        elif typ == "UART_FAULT":
            ftype, key = "UART", ("UART", None, fault)
            direction = a.get("direction", "both" if fault == "DISCONNECT" else "nano_to_pi")
            links = {"both": (self.n2p, self.p2n), "nano_to_pi": (self.n2p,), "pi_to_nano": (self.p2n,)}[direction]
            prob = float(a.get("probability", 1.0))
            if clear:
                for link in (self.n2p, self.p2n):
                    link.faults = LinkFaults()
                was_silent = self.host_silent
                self.host_silent = False
                for k2 in [k for k in self.inj_faults if k[0] == "UART"]:
                    self.inj_faults.pop(k2)
                if self.pv["host_resync_on_reconnect"] or was_silent:
                    self._fevent(t_us, "REQUESTED", "NONE", None, req="SYNC", command="SYNC",
                                 note="automatic re-sync after the link recovered")
                    self._host_send(t_us, "SYNC")
            elif fault == "HOST_SILENT":
                self.host_silent = True
            else:
                for link in links:
                    if fault == "CRC_CORRUPT":
                        link.faults.crc_corrupt = prob
                    elif fault == "DROP":
                        link.faults.drop = prob
                    elif fault == "DUPLICATE":
                        link.faults.duplicate = prob
                    elif fault == "DISCONNECT":
                        link.faults.down = True
            detail = {"fault": fault, "direction": direction, "probability": prob}
        else:   # I2C_FAULT
            ftype, key = "I2C", ("I2C", None, fault)
            if clear:
                self.i2c = I2cFaultState()
                for k2 in [k for k in self.inj_faults if k[0] == "I2C"]:
                    self.inj_faults.pop(k2)
            elif fault == "OFFLINE":
                self.i2c.offline = True
            elif fault == "ERROR":
                self.i2c.error_prob = float(a.get("probability", 1.0))
            elif fault == "DELAY":
                self.i2c.delay_s = float(a["delay_s"])
            elif fault == "SHUNT_ERROR":
                self.i2c.gain_error_extra = float(a["gain_error"])
            detail = {"fault": fault, "probability": a.get("probability"), "delay_s": a.get("delay_s"),
                      "gain_error": a.get("gain_error")}
        self._edge(t_us)
        if clear:
            if typ == "SENSOR_FAULT":
                for k2 in [k for k in self.inj_faults if k[0] == "SENSOR" and k[1] == cell
                           and (k[2] == a["sensor"])]:
                    self.inj_faults.pop(k2)
            elif typ == "AREF_FAULT":
                self.inj_faults.pop(key, None)
            self._fevent(t_us, "REQUESTED", ftype, cell, req="CLEAR", **detail)
            self._fevent(t_us, "RELEASED", ftype, cell, app=0, **detail,
                         note="injected directly into the model; no controller command")
        else:
            obj = {"type": ftype, "cell_id": cell, "active": True}
            obj.update({k: v for k, v in detail.items() if v is not None})
            self.inj_faults[key] = obj
            self._fevent(t_us, "REQUESTED", ftype, cell, req=fault or "AREF", dur=dur, **detail)
            self._fevent(t_us, "APPLIED", ftype, cell, app=fault or "AREF", dur=dur, **detail,
                         note="injected directly into the model; no controller command")
            if dur:
                stop = {"type": typ, "fault": "CLEAR", "t_s": t_us / US + dur, "auto": True}
                if typ == "SENSOR_FAULT":
                    stop.update({"sensor": a["sensor"]} | ({"cell_id": cell} if cell else {}))
                self._push(t_us + int(round(dur * US)), "action", stop)
        # Scenario-injected sensor / UART / I2C faults are not host requests: the Pi never asks for them,
        # so (as on the real rig) they never appear in fault_requested. They live in events.jsonl
        # (REQUESTED/APPLIED/RELEASED with the injection detail) and in fault_modeled_applied only.
        self._refresh_applied(t_us)

    # ------------------------------------------------------------------ run
    def run_all(self) -> dict:
        run = self.run
        # sensor-path faults at t = 0 are present at power-on: the Nano's self test already sees them
        at_power_on = [a for a in run.actions if a["type"] == "SENSOR_FAULT" and float(a["t_s"]) == 0.0]
        for a in at_power_on:
            self._on_action(0, a)
        self._nano_tx(0, self.nano.boot(0, "POWER_ON"))
        self.stats["nano_boots"] += 1
        self._push(0, "sample", (self.sample_chain, 0))
        self._push(0, "truth")
        phase = int(round(self.pv["ina219_poll_phase_s"] * US))
        if phase <= self.end_us:
            self._push(phase, "ina")
        self._push(int(0.5 * US), "host")
        self._fevent(0, "REQUESTED", "NONE", None, req="SYNC", command="SYNC", note="host start-up")
        self._host_send(0, "SYNC")
        for a in run.actions:
            if not any(a is b for b in at_power_on):
                self._push(int(round(float(a["t_s"]) * US)), "action", a)
        drain_us = self.end_us + int(0.5 * US)
        while self.heap:
            t_us, _prio, _n, kind, payload = heapq.heappop(self.heap)
            if t_us > self.end_us:
                if kind == "to_pi" and t_us <= drain_us:
                    self._on_to_pi(t_us, payload)
                continue
            self._advance(t_us)
            if kind == "truth":
                self._on_truth(t_us)
            elif kind == "sample":
                self._on_sample(t_us, payload)
            elif kind == "ina":
                self._on_ina(t_us)
            elif kind == "apply":
                self._apply(t_us, payload)
            elif kind == "to_nano":
                self._on_to_nano(t_us, payload)
            elif kind == "to_pi":
                self._on_to_pi(t_us, payload)
                self.collector.tick(t_us / US)
            elif kind == "action":
                self._on_action(t_us, payload)
            elif kind == "host":
                self._on_host_timer(t_us)
            elif kind == "boot":
                self._on_boot(t_us, payload)
            elif kind == "timer":
                self.timers.discard(t_us)
                self._nano_tx(t_us, self.nano.on_timer(t_us))
                self._sync_outputs(t_us)
            self.last_ok_t = t_us / US
        self._consume_nano_events()
        self.collector.close(run.duration_s)
        self._flush_truth(None)
        for ep in self.episodes.values():
            if ep.get("applied_t") is not None or ep.get("requested_t") is not None:
                self.onsets.append(self._onset_record(ep))
        return self.quality_report()

    def quality_report(self) -> dict:
        cons = self.plant.conservation()
        obs = self.obs_w
        n = max(obs.n, 1)
        vq = obs.c["voltage_quality"]
        tq = obs.c["temperature_quality"]
        cq = obs.c["current_quality"]
        return {
            "schema_version": "cg_sim_quality_report_v1", "run_id": self.run.run_id,
            "scenario_id": self.run.scenario_id, "source": "synthetic",
            "counts": dict(self.stats, observation_records=obs.n, events=self.event_n,
                           expected_nano_samples_5hz=int(self.run.duration_s / 0.2) + 1,
                           expected_telemetry_1hz=int(self.run.duration_s) + 1),
            "sampling": {"sample_period_s": 0.2, "telemetry_period_s": 1.0,
                         "samples_per_telemetry": 5, "physics_dt_s": self.dt},
            "transport": {"nano_to_pi": self.n2p.stats, "pi_to_nano": self.p2n.stats,
                          "pi_collector": self.collector.counters,
                          "pi_rx": {"ok": self.collector.asm.rx_ok, "crc_err": self.collector.asm.rx_crc_err,
                                    "format_err": self.collector.asm.rx_format_err,
                                    "overflow": self.collector.asm.rx_overflow},
                          "nano_rx": {"ok": self.nano.assembler.rx_ok, "crc_err": self.nano.assembler.rx_crc_err,
                                      "format_err": self.nano.assembler.rx_format_err,
                                      "seq_gaps": self.nano.seq_gaps}},
            "observation_quality": {
                "record_status": obs.c["record_status"], "voltage_quality": vq, "temperature_quality": tq,
                "current_quality": cq, "voltage_valid_rate": round(vq.get("VALID", 0) / n, 6),
                "voltage_saturation_rate": round(vq.get("ADC_SATURATED", 0) / n, 6),
                "temperature_saturated_rate": round(tq.get("SATURATED_OR_OPEN", 0) / (4 * n), 6),
                "temperature_valid_rate": round(tq.get("VALID", 0) / (4 * n), 6),
                "current_missing_rate": round(1 - cq.get("VALID", 0) / n, 6),
                "missing_record_rate": round(obs.c["record_status"].get("MISSING_TELEMETRY", 0) / n, 6),
                "label_requested_not_applied_rate": round(obs.c["label_requested_not_applied"] / n, 6),
                "label_applied_not_requested_rate": round(obs.c["label_applied_not_requested"] / n, 6),
                "non_monotonic_timestamps": obs.non_monotonic},
            "fault_onsets": self.onsets,
            "expectation_mismatches": self.expectation_mismatches,
            "conservation": cons,
            "invariants": {"min_truth_cell_voltage_v": round(self.min_v_truth, 9),
                           "negative_voltage_clamps": cons["clamp_events"],
                           "simultaneous_charge_discharge_s": cons["simultaneous_charge_discharge_s"],
                           "max_frame_bytes": max(self.n2p.stats["max_frame_bytes"],
                                                  self.p2n.stats["max_frame_bytes"])},
        }


# --------------------------------------------------------------------------- run / dataset drivers
def run_manifest(run: RunSpec, status: str, last_t: float, files: dict, wall: dict) -> dict:
    content_hash = None
    if files:
        import hashlib
        content_hash = hashlib.sha256(json.dumps({k: v["sha256"] for k, v in sorted(files.items())},
                                                 sort_keys=True).encode()).hexdigest()
    return {
        "schema_version": "cg_sim_run_manifest_v1", "status": status, "last_success_t_sim_s": round(last_t, 6),
        "run_id": run.run_id, "scenario_id": run.scenario_id, "family": run.family, "class_label": run.class_label,
        "repeat_index": run.repeat_index, "description": run.description, "scenario_domain": run.domain,
        "hardware_operable": run.hardware_operable, "simulation_only": run.domain != "hardware_compatible_model",
        "source": "synthetic", "generator_version": GENERATOR_VERSION, "protocol_version": PROTOCOL_VERSION,
        "firmware_behaviour_emulated": FIRMWARE_EMULATED,
        "data_layers": {"truth.jsonl": "simulator ground truth - NOT an ML input",
                        "observations.jsonl": "normalized_sample_v1 (Pi view, 1 Hz)",
                        "events.jsonl": "fault_event_v1", "nano_uart.log": "virtual CG-UART-1.0 frames (SIMULATED DEVICE)",
                        "ina219_raw.jsonl": "virtual Pi INA219 reads (ina219_raw_v1, written with --emit-uart)",
                        "quality_report.json": "checks and statistics"},
        "config_hash": run.config_hash, "dataset_config_hash": run.dataset_config_hash,
        "seeds": {"master_seed": run.master_seed, "run_seed": run.run_seed, "param_group": run.param_group,
                  "streams": ["adc", "ina219", "uart_n2p", "uart_p2n", "params", "initial_conditions"],
                  "derivation": "sha256('cg_sim|master|scenario_id|repeat') -> 63 bit; streams sha256(run_seed|name)"},
        "duration_s": run.duration_s, "physics_dt_s": run.physics_dt_s, "sample_period_s": run.sample_period_s,
        "telemetry_period_s": run.telemetry_period_s, "truth_period_s": run.truth_period_s,
        "fixed_epoch_utc": run.fixed_epoch_utc, "device_id": run.device_id, "pack_id": run.pack_id,
        "split": run.split, "tags": run.tags,
        "dataset_options": {"split_fractions": run.split_fractions, "deployment_normal_share":
                            run.deployment_normal_share, "label_transition_window_s": run.label_window_s},
        "virtual_model_mapping_assumed": run.virtual_model_mapping_assumed,
        "virtual_heater_safety_model_enabled": run.heater_override,
        "physical_harness_verified": False, "physical_fault_verified": False,
        "hardware_authorization": "NONE - synthetic model output; does not authorise any hardware operation",
        "parameters": run.params.to_dict(), "sampled_params": run.sampled_params,
        "assumptions": run.assumptions + ["g_opto=1 is an ideal upper bound for the PC817 leak path",
                                          "relay contact mapping (NO/NC) of RLY1/RLY2 is unverified"],
        "topology": mapping_table(), "hand_check_anchors": anchors(run.pv),
        "actions": run.actions, "files": files, "content_hash": content_hash,
        "operational": wall,
    }


def _wall() -> dict:
    return {"note": "non-deterministic operational metadata; excluded from content hashes",
            "wall_clock_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__}


def run_one(run: RunSpec, out_root: Path, emit_uart: bool | None = None) -> dict:
    out_dir = out_root / run.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    wall = {"started": _wall()}
    (out_dir / "manifest.json").write_text(json.dumps(run_manifest(run, "incomplete", 0.0, {}, wall), indent=2))
    eng = Engine(run, out_dir, emit_uart)
    try:
        qr = eng.run_all()
    except BaseException:
        for w in (eng.truth_w, eng.obs_inner, eng.events_w, eng.uart_w, eng.ina_w):
            w.close()
        wall["error"] = traceback.format_exc(limit=5)
        wall["finished"] = _wall()
        (out_dir / "manifest.json").write_text(
            json.dumps(run_manifest(run, "incomplete", eng.last_ok_t, {}, wall), indent=2))
        raise
    files = {"truth.jsonl": eng.truth_w.close(), "observations.jsonl": eng.obs_inner.close(),
             "events.jsonl": eng.events_w.close()}
    if eng.emit_uart:
        files["nano_uart.log"] = eng.uart_w.close()
        files["ina219_raw.jsonl"] = eng.ina_w.close()
    qtext = dumps(qr)
    (out_dir / "quality_report.json").write_text(qtext + "\n")
    import hashlib
    files["quality_report.json"] = {"records": 1, "sha256": hashlib.sha256((qtext + "\n").encode()).hexdigest()}
    wall["finished"] = _wall()
    man = run_manifest(run, "complete", run.duration_s, files, wall)
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2))
    return man


def simulate(run: RunSpec, keep_records: bool = True) -> Engine:
    """In-memory run (no files) - used by tests and sensitivity analysis."""
    eng = Engine(run, None, emit_uart=False, keep_records=keep_records)
    eng.qr = eng.run_all()
    return eng


def generate_dataset(runs: list[RunSpec], out_root: Path, emit_uart: bool | None = None, log=print) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for run in runs:
        log(f"[cg-sim] generating {run.run_id} ({run.duration_s:g} s, {run.domain})")
        man = run_one(run, out_root, emit_uart)
        summary.append({"run_id": run.run_id, "scenario_id": run.scenario_id, "family": run.family,
                        "class_label": run.class_label, "scenario_domain": run.domain, "split": run.split,
                        "param_group": run.param_group, "status": man["status"], "content_hash": man["content_hash"],
                        "config_hash": run.config_hash})
    ds = {"schema_version": "cg_sim_dataset_manifest_v1", "source": "synthetic",
          "generator_version": GENERATOR_VERSION,
          "dataset_config_hash": runs[0].dataset_config_hash if runs else None,
          "master_seed": runs[0].master_seed if runs else None, "runs": summary,
          "status": "complete" if all(s["status"] == "complete" for s in summary) else "incomplete",
          "notice": "SYNTHETIC data from an unverified hardware model. Not measured. Not a hardware authorization.",
          "operational": _wall()}
    (out_root / "dataset_manifest.json").write_text(json.dumps(ds, indent=2))
    return ds
