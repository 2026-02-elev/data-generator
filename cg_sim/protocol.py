# Author: Yongho Ahn <nanhosoft@gmail.com>
"""CellGuard Nano <-> Pi UART protocol CG-UART-1.0 (frames, CRC, codes).

Frame: ``$<PAYLOAD>*<CRC16_HEX_4>\\n`` with CRC-16/CCITT-FALSE over PAYLOAD only
(poly 0x1021, init 0xFFFF, no reflection, xorout 0).  Max frame 192 bytes
from ``$`` to ``\\n`` inclusive.  Field layouts follow docs/uart_protocol.md of
the new firmware exactly; no fields are added.
"""
from __future__ import annotations

from dataclasses import dataclass

MAX_FRAME = 192
SENTINEL = -32768

STATES = ("BOOT_SAFE", "SELF_TEST", "LOCKED", "READY", "ARMED", "ACTIVE", "TRIPPED")
STATE_NUM = {n: i for i, n in enumerate(STATES)}

TRIP_NAMES = ("NONE", "PACK_OV", "CELL_OV", "OVER_TEMP", "HEARTBEAT_TIMEOUT", "ADC_SATURATED", "TAP_INVERSION",
              "AREF_INVALID", "HOST_TRIP", "WATCHDOG_RESET", "BROWNOUT_RESET", "STALE_SAMPLE", "INTERNAL",
              "CHARGE_NO_RESPONSE", "TAP_STEP", "TEMP_SENSOR_FAULT")
TRIP_CODE = {n: i for i, n in enumerate(TRIP_NAMES)}

# voltageQuality bits (5.1)
VQ_ADC_SATURATED, VQ_TAP_INVERSION, VQ_AREF_INVALID, VQ_STALE, VQ_PACK_NEAR_ZERO = 1, 2, 4, 8, 16
VQ_ERROR_MASK = VQ_ADC_SATURATED | VQ_TAP_INVERSION | VQ_AREF_INVALID | VQ_STALE

# CGS lockMask bits
LOCK_POWER, LOCK_ESR, LOCK_LEAK, LOCK_HEAT, LOCK_MEAS_INVALID, LOCK_NOSYNC, LOCK_TEMP_SENSOR_FAULT = 1, 2, 4, 8, 16, 32, 64
LOCK_SELF_TEST_FAILED = 128
LOCK_NAMES = ("POWER_LOCKED", "ESR_LOCKED", "LEAK_LOCKED", "HEAT_LOCKED", "MEAS_INVALID", "NOSYNC", "TEMP_SENSOR_FAULT",
              "SELF_TEST_FAILED")

# Power-on self test (firmware 0.2.0, docs/self_test.md): CGE SELF_TEST requested = fail bits, commanded = warn bits
SELF_TEST_FAIL = ("AREF", "ADC_SATURATED", "TAP_INVERSION", "ADC_UNSTABLE", "NTC_FAULT", "CALIBRATION", "RESET_CAUSE")
SELF_TEST_WARN = ("PACK_NEAR_ZERO", "NTC_SATURATED", "CAL_NOMINAL", "HW_LOCKED", "SIM_OR_BENCH")
STF = {n: 1 << i for i, n in enumerate(SELF_TEST_FAIL)}
STW = {n: 1 << i for i, n in enumerate(SELF_TEST_WARN)}
STF_LOCKING = 0xFF & ~STF["RESET_CAUSE"]


def lock_names(mask: int) -> list:
    return [n for i, n in enumerate(LOCK_NAMES) if mask >> i & 1]

# CGV flags bits
CGV_FLAGS = ("MAP_VERIFIED", "THERMAL_PROTECTION_VERIFIED", "CURRENT_SENSOR_DECLARED", "PACK_RELAY_VERIFIED",
             "ESR_RELAY_VERIFIED", "POWER_MOS_VERIFIED", "R17_VERIFIED", "NTC_HW_REVISED", "BENCH_BUILD",
             "HOST_SIM_BUILD", "POWER_UNLOCKED", "ESR_UNLOCKED", "LEAK_UNLOCKED", "HEAT_UNLOCKED")
CGV_BIT = {n: i for i, n in enumerate(CGV_FLAGS)}
PHYSICAL_VERIFICATION_FLAGS = CGV_FLAGS[:7]

EVENT_CODES = ("BOOT", "SYNC", "ARM", "DISARM", "STATE", "TRIP", "RESET", "RELAY_ON", "RELAY_OFF", "CHARGE_START",
               "CHARGE_STOP", "DISCHARGE_START", "DISCHARGE_STOP", "ESR_START", "ESR_STOP", "LEAK_START",
               "LEAK_STOP", "HEAT_START", "HEAT_SET", "HEAT_STOP", "BENCH_ON", "BENCH_OFF", "SELF_TEST")

ACK_DETAILS = ("NONE", "ALREADY", "OLDSEQ", "NOT_TRIPPED", "PENDING")
ERR_REASONS = ("BAD_FORMAT", "BAD_ARGS", "UNKNOWN_CMD", "NOSYNC", "OLDSEQ", "NOT_ARMED", "TRIPPED", "BAD_STATE",
               "HARDWARE_LOCKED", "MEAS_INVALID", "CONFLICT", "DEADTIME", "LIMIT", "CONCURRENCY", "TEMP_INVALID",
               "RESET_BLOCKED", "SELF_TEST_FAILED")

COMMANDS = ("SYNC", "PING", "STATUS", "RAW", "CAL", "ARM", "OFF", "TRIP", "RESET", "CHARGE", "DISCHARGE", "ESR",
            "LEAK", "HEAT", "BENCH", "SELFTEST")
CMD_ARGC = {"SYNC": 0, "PING": 0, "STATUS": 0, "RAW": 0, "CAL": 0, "ARM": 0, "OFF": 0, "TRIP": 0, "RESET": 0, "SELFTEST": 0,
            "CHARGE": 1, "DISCHARGE": 1, "ESR": 2, "LEAK": 2, "HEAT": 2, "BENCH": 2}

FIELD_COUNT = {"CGA": 4, "CGT": 23, "CGS": 17, "CGD": 10, "CGE": 8, "CGV": 5, "CGK": 16}

CGT_FIELDS = ("seq", "millis", "v1_mV", "v2_mV", "v3_mV", "v4_mV", "t1_cC", "t2_cC", "t3_cC", "t4_cC", "charge",
              "discharge", "armed", "esrMask", "leakMask", "heat1", "heat2", "heat3", "heat4", "trip",
              "voltageQuality", "tempQualityMask")
CGS_FIELDS = ("seq", "millis", "state", "trip", "relay", "lockMask", "hbAge_ms", "lastCmdSeq", "rxOk", "rxCrcErr",
              "rxFormatErr", "rxOverflow", "resetFlags", "loopOverruns", "freeRam", "bandgapRaw")
CGD_FIELDS = ("seq", "rawA0", "rawA1", "rawA2", "rawA3", "rawA4", "rawA5", "rawA6", "rawA7")
CGE_FIELDS = ("eventSeq", "millis", "eventCode", "cell_id", "requested", "commanded", "reason")
CGK_FIELDS = ("seq", "calSource", "calId", "aref_mV", "v5_mV", "gain0_ppm", "gain1_ppm", "gain2_ppm", "gain3_ppm",
              "off0_mV", "off1_mV", "off2_mV", "off3_mV", "ntcB_K", "ntcR25_ohm")

_STRING_FIELDS = {("CGS", "state"), ("CGE", "eventCode"), ("CGE", "reason"), ("CGK", "calSource"), ("CGK", "calId")}


class ProtocolError(ValueError):
    def __init__(self, kind: str, msg: str):
        super().__init__(f"{kind}: {msg}")
        self.kind = kind           # CRC | FORMAT | LENGTH


def crc16_ccitt_false(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _check_payload_chars(payload: str) -> None:
    for ch in payload:
        o = ord(ch)
        if o < 0x20 or o > 0x7E or ch in "$*":
            raise ProtocolError("FORMAT", f"illegal payload character {ch!r}")


def build_frame(payload: str) -> str:
    """Return the full line including the trailing '\\n'."""
    _check_payload_chars(payload)
    line = f"${payload}*{crc16_ccitt_false(payload.encode('ascii')):04X}\n"
    if len(line) > MAX_FRAME:
        raise ProtocolError("LENGTH", f"frame {len(line)} bytes > {MAX_FRAME}")
    return line


def parse_int(s: str, signed: bool = True) -> int:
    """Strict decimal integer: no leading '+', no spaces, no empty fields."""
    if s == "" or s.strip() != s:
        raise ProtocolError("FORMAT", f"bad integer field {s!r}")
    body = s[1:] if (signed and s.startswith("-")) else s
    if body == "" or not body.isdigit() or not body.isascii():
        raise ProtocolError("FORMAT", f"bad integer field {s!r}")
    return int(s)


def parse_line(line: str) -> str:
    """Validate a single line (with or without the newline) and return its payload."""
    raw = line
    if len(raw.encode("ascii", "replace")) > MAX_FRAME:
        raise ProtocolError("LENGTH", f"frame longer than {MAX_FRAME} bytes")
    line = line.rstrip("\n").rstrip("\r")
    if not line.startswith("$"):
        raise ProtocolError("FORMAT", "missing '$'")
    star = line.rfind("*")
    if star < 0 or len(line) - star - 1 != 4:
        raise ProtocolError("FORMAT", "missing '*CRC4'")
    payload, crc_txt = line[1:star], line[star + 1:]
    try:
        _check_payload_chars(payload)
    except ProtocolError:
        raise
    if any(c not in "0123456789ABCDEF" for c in crc_txt):
        raise ProtocolError("FORMAT", f"CRC must be 4 upper-case hex digits, got {crc_txt!r}")
    if int(crc_txt, 16) != crc16_ccitt_false(payload.encode("ascii")):
        raise ProtocolError("CRC", "CRC mismatch")
    return payload


@dataclass
class Frame:
    kind: str
    fields: dict
    payload: str


def decode_payload(payload: str) -> Frame:
    parts = payload.split(",")
    kind = parts[0]
    if kind == "CGC":
        if len(parts) < 3:
            raise ProtocolError("FORMAT", "CGC needs seq and command")
        return Frame("CGC", {"seq": parts[1], "cmd": parts[2], "args": parts[3:]}, payload)
    if kind not in FIELD_COUNT:
        raise ProtocolError("FORMAT", f"unknown frame type {kind!r}")
    if len(parts) != FIELD_COUNT[kind]:
        raise ProtocolError("FORMAT", f"{kind} needs {FIELD_COUNT[kind]} fields, got {len(parts)}")
    names = {"CGT": CGT_FIELDS, "CGS": CGS_FIELDS, "CGD": CGD_FIELDS, "CGE": CGE_FIELDS, "CGK": CGK_FIELDS}.get(kind)
    f: dict = {}
    if kind == "CGA":
        f = {"seq": parse_int(parts[1]), "status": parts[2], "detail": parts[3]}
        if f["status"] not in ("OK", "ERR"):
            raise ProtocolError("FORMAT", "CGA status must be OK|ERR")
        allowed = ACK_DETAILS if f["status"] == "OK" else ERR_REASONS
        if f["detail"] not in allowed:
            raise ProtocolError("FORMAT", f"unknown CGA detail {f['detail']!r}")
    elif kind == "CGV":
        f = {"firmware_version": parts[1], "protocol_version": parts[2], "map_ver": parts[3],
             "flags": parse_int(parts[4], signed=False)}
    else:
        for name, txt in zip(names, parts[1:]):
            f[name] = txt if (kind, name) in _STRING_FIELDS else parse_int(txt)
        if kind == "CGT":
            _range_check(f, ("seq",), 0, 65535)
            _range_check(f, ("charge", "discharge", "armed"), 0, 1)
            _range_check(f, ("esrMask", "leakMask"), 0, 15)
            _range_check(f, ("heat1", "heat2", "heat3", "heat4", "trip", "tempQualityMask"), 0, 255)
            _range_check(f, ("voltageQuality",), 0, 31)
        elif kind == "CGS":
            if f["state"] not in STATES:
                raise ProtocolError("FORMAT", f"unknown state {f['state']!r}")
        elif kind == "CGD":
            _range_check(f, CGD_FIELDS[1:], 0, 1023)
        elif kind == "CGE":
            if f["eventCode"] not in EVENT_CODES:
                raise ProtocolError("FORMAT", f"unknown event code {f['eventCode']!r}")
            _range_check(f, ("cell_id",), 0, 4)
    return Frame(kind, f, payload)


def _range_check(f: dict, names, lo: int, hi: int) -> None:
    for n in names:
        if not lo <= f[n] <= hi:
            raise ProtocolError("FORMAT", f"{n}={f[n]} outside {lo}..{hi}")


# --------------------------------------------------------------------------- encoders
def cgc(seq: int, cmd: str, *args) -> str:
    return ",".join(["CGC", str(seq), cmd] + [str(a) for a in args])


def cga(seq: int, ok: bool, detail: str) -> str:
    return f"CGA,{seq},{'OK' if ok else 'ERR'},{detail}"


def cgt(values: dict) -> str:
    return "CGT," + ",".join(str(int(values[k])) for k in CGT_FIELDS)


def cgs(values: dict) -> str:
    return "CGS," + ",".join(str(values[k]) for k in CGS_FIELDS)


def cgd(seq: int, raw: list) -> str:
    return "CGD," + ",".join(str(x) for x in [seq] + list(raw))


def cge(event_seq: int, millis: int, code: str, cell_id: int, requested: int, commanded: int, reason: str) -> str:
    if code not in EVENT_CODES:
        raise ValueError(code)
    return f"CGE,{event_seq},{millis},{code},{cell_id},{requested},{commanded},{reason}"


def cgv(fw: str, proto: str, map_ver: str, flags: int) -> str:
    return f"CGV,{fw},{proto},{map_ver},{flags}"


def cgk(values: dict) -> str:
    return "CGK," + ",".join(str(values[k]) for k in CGK_FIELDS)


def temp_quality_code(mask: int, cell_id: int) -> int:
    return (mask >> (2 * (cell_id - 1))) & 3


def voltage_quality_name(bits: int) -> str:
    """Normalized voltage_quality with priority AREF > SAT > INVERSION > MISSING(STALE) > VALID."""
    if bits & VQ_AREF_INVALID:
        return "AREF_INVALID"
    if bits & VQ_ADC_SATURATED:
        return "ADC_SATURATED"
    if bits & VQ_TAP_INVERSION:
        return "TAP_INVERSION"
    if bits & VQ_STALE:
        return "MISSING"
    return "VALID"


# --------------------------------------------------------------------------- stream assembler
class LineAssembler:
    """Byte-stream reassembly per protocol section 2 (noise, '$' restart, overflow)."""

    def __init__(self):
        self.buf: list[str] | None = None
        self.discarding = False
        self.rx_ok = self.rx_crc_err = self.rx_format_err = self.rx_overflow = 0

    def feed(self, text: str) -> list[str]:
        """Feed characters; return list of CRC-valid payloads."""
        out = []
        for ch in text:
            if self.discarding:
                if ch == "\n":
                    self.discarding = False
                continue
            if ch == "$":
                if self.buf is not None:
                    self.rx_format_err += 1
                self.buf = ["$"]
                continue
            if self.buf is None:
                continue                      # noise before '$'
            self.buf.append(ch)
            if len(self.buf) > MAX_FRAME:
                self.rx_overflow += 1
                self.buf = None
                self.discarding = ch != "\n"
                continue
            if ch == "\n":
                line = "".join(self.buf)
                self.buf = None
                try:
                    out.append(parse_line(line))
                    self.rx_ok += 1
                except ProtocolError as e:
                    if e.kind == "CRC":
                        self.rx_crc_err += 1
                    elif e.kind == "LENGTH":
                        self.rx_overflow += 1
                    else:
                        self.rx_format_err += 1
        return out
