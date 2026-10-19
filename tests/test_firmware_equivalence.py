# Cross-check: generator's virtual Nano vs. the real firmware logic (host simulator)
# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Drives the same scripted session (ADC values, commands, timing) through

* the firmware's host simulator (``arudino-firmware/tests/host``, the real C++
  controller compiled for the PC), and
* ``cg_sim.controller.VirtualNano``,

and requires identical ACKs and identical CGE event sequences. Skipped when the
firmware checkout (CELLGUARD_FIRMWARE_DIR or ../arudino-firmware) or g++ is
not available.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from cg_sim.controller import Gates, VirtualNano
from cg_sim.scenario import expand_runs, load_config

ROOT = Path(__file__).resolve().parents[1]
FW = Path(os.environ.get("CELLGUARD_FIRMWARE_DIR", ROOT.parent / "arudino-firmware"))


def tap_raw(mv: float) -> int:
    return min(1023, int(mv * 43.0 / 90.0 / 2500.0 * 1023.0 + 0.5))


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def frame(payload: str) -> str:
    return f"${payload}*{crc16(payload.encode()):04X}"


def payloads(lines):
    """Firmware lines are full frames ("$...*CRC"); VirtualNano returns bare payloads."""
    return [l[1:-5] if l.startswith("$") else l for l in lines if l and not l.startswith("#")]


class Firmware:
    def __init__(self, sim: str):
        self.p = subprocess.Popen([sim, "--gates", "unlocked"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.out = payloads(self._done())
        self.t = 0

    def _done(self):
        lines = []
        for line in self.p.stdout:
            line = line.rstrip("\n")
            if line == "#DONE":
                return lines
            lines.append(line)
        raise RuntimeError("simulator exited")

    def _ctl(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        self.out += payloads(self._done())

    def set_taps(self, taps_mv):
        self._ctl("TAPS " + " ".join(str(v) for v in taps_mv))

    def set_ntc_raw(self, cell, raw):
        self._ctl(f"NTCRAW {cell} {raw}")

    def advance_to(self, t_ms):
        if t_ms > self.t:
            self._ctl(f"ADV {t_ms - self.t}")
            self.t = t_ms

    def cmd(self, payload):
        self._ctl("TX " + payload)

    def close(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        self.p.wait(timeout=5)


class Virtual:
    def __init__(self, pv):
        self.n = VirtualNano(pv, Gates(power=True, esr=True, leak=True, heat=True))
        self.raw = [tap_raw(1200 * (i + 1)) for i in range(4)] + [1023] * 4
        self.t = 0
        self.out = payloads(self.n.boot(0, "POWER_ON"))
        self.sampled0 = False  # like the host simulator: the first sample is taken by the first poll (ADV)

    def _sample(self, t_ms):
        us = t_ms * 1000
        self.out += payloads(self.n.on_sample(us, {"raw": list(self.raw), "bandgap_raw": 450}))

    def set_taps(self, taps_mv):
        self.raw[:4] = [tap_raw(v) for v in taps_mv]

    def set_ntc_raw(self, cell, raw):
        self.raw[3 + cell] = raw

    def advance_to(self, t_ms):
        if not self.sampled0:
            self.sampled0 = True
            self._sample(0)
        while self.t < t_ms:
            self.t += 10
            due = self.n.next_due()
            if due is not None and due <= self.t * 1000:
                self.out += payloads(self.n.on_timer(self.t * 1000))
            if self.t % 200 == 0:
                self._sample(self.t)

    def cmd(self, payload):
        self.out += payloads(self.n.handle_payload(self.t * 1000, payload))

    def close(self):
        pass


def script(dev):
    """Returns nothing; every frame lands in dev.out."""
    seq = iter(range(1, 1000))

    def c(text, at=None):
        if at is not None:
            dev.advance_to(at)
        dev.cmd(f"CGC,{next(seq)},{text}")

    dev.set_taps([300, 600, 900, 1200])
    dev.advance_to(600)
    c("ARM")                       # NOSYNC
    c("SYNC")
    c("ARM")
    c("DISCHARGE,1")               # PENDING
    c("CHARGE,1", 650)             # CONFLICT
    c("ESR,2,1", 700)
    c("LEAK,1,1")
    c("LEAK,3,1")
    c("LEAK,4,1")                  # CONCURRENCY
    c("HEAT,1,40")                 # TEMP_INVALID (saturated NTC)
    c("ESR,2,0", 900)
    c("PING", 1500)
    dev.set_taps([200, 400, 600, 800])
    c("PING", 2000)
    dev.set_taps([150, 600, 900, 1200])  # cell1 0.15 V -> discharge stop
    c("PING", 2400)
    c("DISCHARGE,1", 2800)         # LIMIT
    c("OFF", 3000)
    c("ARM", 3200)
    dev.set_taps([300, 600, 900, 1200])
    c("CHARGE,1", 3400)
    dev.set_ntc_raw(2, 2)          # NTC short while charging -> TEMP_SENSOR_FAULT
    dev.advance_to(4000)
    c("RESET")                     # NTC still shorted but reset conditions only check voltages/temps
    dev.set_ntc_raw(2, 1023)
    c("ARM", 4400)
    dev.advance_to(10000)          # no heartbeat -> HEARTBEAT_TIMEOUT
    c("SYNC", 10200)
    c("RESET")
    c("ARM", 10400)
    dev.set_taps([1300, 2600, 3900, 5100])  # pack over-voltage
    dev.advance_to(11000)


def ntc_raw(c: float) -> int:
    import math
    t = c + 273.15
    r = 10000.0 * math.exp(3950.0 * (1.0 / t - 1.0 / 298.15))
    return min(1023, int(5000.0 * r / (10000.0 + r) / 2500.0 * 1023.0 + 0.5))


def script2(dev):
    """Normal charge stop, relay sequencing, dead-time, no-response trip, heater limits, ESR timeout."""
    seq = iter(range(1, 100000))

    def c(text, at=None):
        if at is not None:
            dev.advance_to(at)
        dev.cmd(f"CGC,{next(seq)},{text}")

    def hold(until):  # keep the heartbeat alive while time passes
        while dev.t + 1000 <= until:
            c("PING", dev.t + 1000)
        dev.advance_to(until)

    dev.set_taps([1000, 2000, 3000, 4000])
    dev.advance_to(600)
    c("SYNC")
    c("ARM")
    c("CHARGE,1")
    hold(2000)
    dev.set_taps([1205, 2410, 3615, 4820])     # pack limit
    hold(2600)
    c("CHARGE,1")                               # LIMIT
    dev.set_taps([1000, 2000, 3000, 4000])
    c("DISCHARGE,1", 2800)
    c("DISCHARGE,0", 3400)
    c("CHARGE,1", 3450)                         # DEADTIME
    c("CHARGE,1", 3800)
    c("CHARGE,0", 4200)
    dev.set_taps([0, 0, 0, 0])                  # harness unplugged: looks like an empty pack
    hold(4600)
    c("DISCHARGE,1")                            # LIMIT (cells at 0 V)
    c("CHARGE,1")
    hold(9000)                                  # CHARGE_NO_RESPONSE
    dev.set_taps([1000, 2000, 3000, 4000])
    hold(9400)
    c("RESET")
    c("ARM")
    dev.set_ntc_raw(3, ntc_raw(35.0))
    hold(9800)
    c("HEAT,3,200")                             # CONCURRENCY (> 128)
    c("HEAT,3,100")
    c("HEAT,3,60", 10000)                       # HEAT_SET
    dev.set_ntc_raw(3, ntc_raw(53.0))
    hold(10400)                                 # TEMP_SOFT_LIMIT
    c("HEAT,3,60")                              # LIMIT (>= 52 C)
    dev.set_ntc_raw(3, 1023)
    c("ESR,4,1", 10600)
    hold(10600 + 600000 + 1000)                 # ESR max on-time
    c("OFF")


def script3(dev):
    """Power-on self test failure, latch, repair, SELFTEST re-check and its state rules."""
    seq = iter(range(1, 1000))

    def c(text, at=None):
        if at is not None:
            dev.advance_to(at)
        dev.cmd(f"CGC,{next(seq)},{text}")

    dev.set_taps([1000, 2000, 3000, 4000])
    dev.set_ntc_raw(2, 0)                       # NTC 2 shorted at power-on -> POST FAIL
    c("SELFTEST")                               # NOSYNC
    c("SYNC")
    c("SELFTEST", 0)                            # boot check still running -> PENDING
    c("ARM", 600)                               # SELF_TEST_FAILED
    dev.set_ntc_raw(2, 1023)
    c("ARM", 1000)                              # still latched
    c("SELFTEST")
    c("ARM", 1100)                              # BAD_STATE while checking
    dev.set_taps([1000, 2100, 3000, 4000])      # tap 2 jumps during the check -> ADC_UNSTABLE
    dev.advance_to(1300)
    dev.set_taps([1000, 2000, 3000, 4000])
    c("PING", 2000)
    c("SELFTEST", 2200)
    c("PING", 3000)
    c("ARM")
    c("SELFTEST")                               # BAD_STATE when armed
    c("TRIP")
    c("SELFTEST")                               # TRIPPED
    c("RESET", 3400)
    c("SELFTEST")
    dev.advance_to(4400)


def acks(out):
    return [p for p in out if p.startswith("CGA,")]


def events(out):
    # code, cell, requested, commanded, reason (millis may differ by the 10 ms loop granularity)
    return [tuple(p.split(",")[3:8]) for p in out if p.startswith("CGE,")]


@pytest.fixture(scope="module", params=[script, script2, script3],
                ids=["faults_and_trips", "limits_and_timers", "self_test"])
def outputs(request):
    host = FW / "tests" / "host"
    if not (host / "Makefile").exists() or shutil.which("g++") is None:
        pytest.skip("firmware checkout or g++ not available")
    subprocess.run(["make", "-s", "-C", str(host), "sim"], check=True)
    runs = expand_runs(load_config(ROOT / "examples" / "small_demo.yaml"))
    fw, vn = Firmware(str(host / "build" / "nano_host_sim")), Virtual(dict(runs[0].pv))
    try:
        request.param(fw)
        request.param(vn)
    finally:
        fw.close()
    return fw.out, vn.out


def test_same_acks(outputs):
    fw, vn = outputs
    assert acks(vn) == acks(fw)


def test_same_event_sequence(outputs):
    fw, vn = outputs
    assert events(vn) == events(fw)
