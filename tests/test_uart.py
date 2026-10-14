# Author: Yongho Ahn <nanhosoft@gmail.com>
"""CG-UART-1.0 framing, CRC, parser robustness and the Pi-side integration (spec 7.4 / 11.2)."""
import json

import pytest

from cg_sim import protocol as P
from cg_sim.normalize import EdgeCollector


def test_crc_known_vector():
    assert P.crc16_ccitt_false(b"123456789") == 0x29B1


def test_frame_roundtrip_and_crc_scope():
    line = P.build_frame("CGC,1,PING")
    assert line == f"$CGC,1,PING*{P.crc16_ccitt_false(b'CGC,1,PING'):04X}\n"
    assert P.parse_line(line) == "CGC,1,PING"
    assert P.parse_line(line.rstrip("\n") + "\r\n") == "CGC,1,PING"


@pytest.mark.parametrize("bad,kind", [
    ("$CGC,1,PING*0000\n", "CRC"),
    ("CGC,1,PING*1234\n", "FORMAT"),
    ("$CGC,1,PING\n", "FORMAT"),
    ("$CGC,1,PING*29b1\n", "FORMAT"),        # lower-case hex not allowed
    ("$" + "A" * 190 + "*0000\n", "LENGTH"),
])
def test_malformed_frames_rejected(bad, kind):
    with pytest.raises(P.ProtocolError) as e:
        P.parse_line(bad)
    assert e.value.kind == kind


def test_corrupted_payload_is_detected():
    line = P.build_frame("CGT," + ",".join(["1"] * 22))
    bad = line[:6] + ("2" if line[6] != "2" else "3") + line[7:]
    with pytest.raises(P.ProtocolError) as e:
        P.parse_line(bad)
    assert e.value.kind == "CRC"


def test_strict_integers():
    for s in ("+1", " 1", "", "1 ", "0x1", "1.0"):
        with pytest.raises(P.ProtocolError):
            P.parse_int(s)
    assert P.parse_int("-32768") == -32768


def test_field_counts_match_protocol():
    assert P.FIELD_COUNT == {"CGA": 4, "CGT": 23, "CGS": 17, "CGD": 10, "CGE": 8, "CGV": 5, "CGK": 16}
    with pytest.raises(P.ProtocolError):
        P.decode_payload("CGT," + ",".join(["0"] * 21))         # one field short
    with pytest.raises(P.ProtocolError):
        P.decode_payload("CGA,1,OK,SOMETHING")                  # unknown detail


def test_worst_case_frames_fit_192_bytes():
    worst_cgt = {k: 0 for k in P.CGT_FIELDS}
    worst_cgt.update({"seq": 65535, "millis": 4294967295, "v1_mV": -32768, "v2_mV": -32768, "v3_mV": -32768,
                      "v4_mV": -32768, "t1_cC": -32768, "t2_cC": -32768, "t3_cC": -32768, "t4_cC": -32768,
                      "esrMask": 15, "leakMask": 15, "heat1": 255, "heat2": 255, "heat3": 255, "heat4": 255,
                      "trip": 255, "voltageQuality": 31, "tempQualityMask": 255, "charge": 1, "discharge": 1,
                      "armed": 1})
    assert len(P.build_frame(P.cgt(worst_cgt))) <= P.MAX_FRAME
    worst_cgs = {k: 65535 for k in P.CGS_FIELDS}
    worst_cgs.update({"millis": 4294967295, "state": "SELF_TEST", "hbAge_ms": 999999, "lastCmdSeq": 65535})
    assert len(P.build_frame(P.cgs(worst_cgs))) <= P.MAX_FRAME
    assert len(P.build_frame(P.cge(65535, 4294967295, "DISCHARGE_START", 4, 255, 255, "CELL_UNDERVOLTAGE"))) \
        <= P.MAX_FRAME
    assert len(P.build_frame(P.cgd(65535, [1023] * 8))) <= P.MAX_FRAME


def test_line_assembler_noise_restart_overflow():
    asm = P.LineAssembler()
    good = P.build_frame("CGC,7,PING")
    out = asm.feed("garbage" + good + "$CGC,8" + good + "$" + "X" * 300 + "\n" + good.replace("PING", "PONG"))
    assert out == ["CGC,7,PING", "CGC,7,PING"]
    assert asm.rx_format_err == 1 and asm.rx_overflow == 1 and asm.rx_crc_err == 1


def test_seq_wrap_dedup_and_missing_slots_in_collector():
    pv = {"time_guard_s": 0.005, "ina219_present": True, "ina219_max_age_s": 0.5, "ina219_sign_correction": 1}

    class W:
        def __init__(self):
            self.rows = []

        def write(self, r):
            self.rows.append(r)

    from cg_sim.normalize import Timeline, parse_epoch
    meta = {"device_id": "d", "pack_id": "p", "run_id": "r", "scenario_id": "C-01_x", "seed": 1,
            "config_hash": "x", "scenario_domain": "hardware_compatible_model", "hardware_operable": True}
    w = W()
    col = EdgeCollector(meta, pv, w, parse_epoch("2026-10-14T00:00:00Z"), Timeline([]), Timeline([]))

    def cgt(seq, ms):
        v = {k: 0 for k in P.CGT_FIELDS}
        v.update({"seq": seq, "millis": ms, "v1_mV": 1000, "v2_mV": 1000, "v3_mV": 1000, "v4_mV": 1000,
                  "t1_cC": P.SENTINEL, "t2_cC": P.SENTINEL, "t3_cC": P.SENTINEL, "t4_cC": P.SENTINEL,
                  "tempQualityMask": 0b01010101})
        return P.build_frame(P.cgt(v))
    t = 0.01
    for seq, ms in ((65534, 0), (65535, 1000), (65535, 1000), (0, 2000), (2, 4000)):   # dup + wrap + gap
        col.on_line(t + ms / 1000, cgt(seq, ms))
    col.close(4.0)
    st = [r["record_status"] for r in w.rows]
    assert st == ["OK", "OK", "OK", "MISSING_TELEMETRY", "OK"]
    assert col.counters["cgt_duplicate"] == 1 and col.counters["seq_wraps"] == 1
    miss = w.rows[3]
    assert miss["cell_voltage_v"] == [None] * 4 and miss["voltage_quality"] == "MISSING"
    assert w.rows[0]["cumulative_tap_voltage_v"] == [1.0, 2.0, 3.0, 4.0]
    assert w.rows[0]["pack_current_a"] is None and w.rows[0]["current_quality"] == "MISSING"


def test_generated_uart_log_parses_and_telemetry_is_1hz(demo_dataset):
    run = demo_dataset / "N-02_demo_normal_charge__r00"
    kinds = {}
    for line in open(run / "nano_uart.log"):
        _t, direction, frame = line.rstrip("\n").split(" ", 2)
        assert direction in ("P>N", "N>P")
        assert len(frame) + 1 <= P.MAX_FRAME
        f = P.decode_payload(P.parse_line(frame))
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    man = json.loads((run / "manifest.json").read_text())
    assert kinds["CGT"] == int(man["duration_s"]) + 1 == kinds["CGS"]
    assert kinds["CGV"] >= 1 and kinds["CGE"] >= 3 and kinds["CGC"] > 0 and kinds["CGD"] > 0


def test_crc_errors_only_inside_fault_window_and_seq_wraps(demo_dataset):
    run = demo_dataset / "C-01_demo_uart_errors__r00"
    q = json.loads((run / "quality_report.json").read_text())
    assert q["transport"]["nano_to_pi"]["corrupted"] > 0
    assert q["transport"]["pi_rx"]["crc_err"] == q["transport"]["nano_to_pi"]["corrupted"]
    assert q["transport"]["pi_collector"]["seq_wraps"] >= 1
    assert q["transport"]["pi_collector"]["cgt_duplicate"] >= 1
    windows = [(8, 14.5), (18, 24.5), (28, 34.5)]
    for line in open(run / "nano_uart.log"):
        t, _d, frame = line.rstrip("\n").split(" ", 2)
        try:
            P.parse_line(frame)
        except P.ProtocolError as e:
            assert e.kind == "CRC" and any(a <= float(t) <= b for a, b in windows)


def test_ina219_raw_log_backs_the_current_fields(demo_dataset):
    """ina219_raw.jsonl (same format as the measured collector's ina219-*.jsonl) holds every read the
    virtual Pi made; each observation's current is one of those reads, already available at CGT receipt."""
    run = demo_dataset / "N-02_demo_normal_charge__r00"
    reads = [json.loads(l) for l in open(run / "ina219_raw.jsonl")]
    assert reads and all(r["schema_version"] == "ina219_raw_v1" for r in reads)
    assert all(r["available_utc"] >= r["sampled_utc"] for r in reads)
    assert all((r["current_a"] is None) == (r["quality"] != "VALID") for r in reads)
    by_time = {r["sampled_utc"][:23]: r for r in reads}  # observations carry ms resolution
    used = 0
    for o in map(json.loads, open(run / "observations.jsonl")):
        if o["current_quality"] == "VALID":
            r = by_time[o["ina219_sampled_utc"][:23]]
            assert r["current_a"] == o["pack_current_a"] and r["available_utc"][:23] <= o["pi_received_utc"][:23]
            used += 1
    assert used > 0


def test_no_ina219_means_no_reads_and_unavailable(tmp_path):
    from cg_sim.scenario import expand_runs
    from cg_sim.scheduler import generate_dataset
    from conftest import base_cfg

    cfg = base_cfg(scenarios=[{"id": "C-03x_ina_absent", "duration_s": 5, "params": {"ina219_present": False},
                               "actions": [{"t_s": 0, "type": "ARM"}]}])
    generate_dataset(expand_runs(cfg), tmp_path, emit_uart=True, log=lambda *_: None)
    run = next(p for p in tmp_path.iterdir() if p.is_dir())
    assert (run / "ina219_raw.jsonl").read_text() == ""
    obs = [json.loads(l) for l in open(run / "observations.jsonl")]
    assert {o["current_quality"] for o in obs} == {"INA219_UNAVAILABLE"}
    assert all(o["pack_current_a"] is None and o["ina219_sampled_utc"] is None for o in obs)
