# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Virtual Nano FSM / thresholds / command semantics (CG-UART-1.0) and observation-only protection."""
import pytest
from conftest import cge_codes, default_pv, run_scenario

from cg_sim import protocol as P
from cg_sim.controller import Gates, VirtualNano
from cg_sim.sensors import ntc_tempout_v, tap_raw_ideal

OPEN_GATES = Gates(power=True, esr=True, leak=True, heat=True)


def adc_for(taps, temps=(22.0,) * 4, ntc_raw=None):
    raw = [tap_raw_ideal(v) for v in taps]
    raw += ntc_raw if ntc_raw is not None else [min(1023, round(ntc_tempout_v(t) / 2.5 * 1023)) for t in temps]
    return {"raw": raw, "bandgap_raw": 450}


def taps_of(cells):
    out, acc = [], 0.0
    for c in cells:
        acc += c
        out.append(acc)
    return out


class Rig:
    def __init__(self, gates=OPEN_GATES, cells=(1.0, 1.0, 1.0, 1.0), **pv_over):
        self.n = VirtualNano(default_pv(**pv_over), gates)
        self.n.boot(0)
        self.t = 0
        self.seq = 0
        self.sample(cells, t_ms=0)            # power-on self test: three 5 Hz samples
        self.sample(cells)
        self.sample(cells)

    def sample(self, cells=(1.0,) * 4, temps=(22.0,) * 4, ntc_raw=None, t_ms=None, taps=None):
        self.t = self.t + 200_000 if t_ms is None else t_ms * 1000
        out = self.n.on_sample(self.t, adc_for(taps if taps is not None else taps_of(cells), temps, ntc_raw))
        return out + self.timers()

    def timers(self, upto=None):
        """Run the relay sequencer timers that are due (MOS ON / relay OFF after 50 ms)."""
        out = []
        upto = self.t if upto is None else upto
        while self.n.next_due() is not None and self.n.next_due() <= upto:
            out += self.n.on_timer(self.n.next_due())
        return out

    def settle(self):
        """Let 60 ms pass (relay settle) without a new sample."""
        self.t += 60_000
        return self.timers()

    def cmd(self, *parts, seq=None):
        if seq is None:
            self.seq = (self.seq + 1) & 0xFFFF
            seq = self.seq
        return self.n.handle_payload(self.t, P.cgc(seq, *parts))

    def codes(self):
        return [(e["code"], e["reason"]) for e in self.n.events]


def test_boot_sequence_and_default_locked_build():
    r = Rig(gates=Gates())
    assert r.n.state == "LOCKED"
    assert ("STATE", "SELF_TEST") in r.codes()
    assert r.cmd("ARM")[0] == "CGA,1,ERR,NOSYNC"
    assert r.cmd("PING")[0] == "CGA,2,OK,NONE"
    assert r.cmd("SYNC")[0] == "CGA,3,OK,NONE"
    assert r.cmd("ARM")[0] == "CGA,4,ERR,HARDWARE_LOCKED"
    assert r.cmd("CHARGE", 1)[0] == "CGA,5,ERR,NOT_ARMED"


def test_arm_does_not_drive_outputs():
    r = Rig()
    assert r.n.state == "READY"
    r.cmd("SYNC")
    assert r.cmd("ARM")[0].endswith("OK,NONE")
    assert r.n.state == "ARMED"
    assert r.n.outputs() == (False, False, False, (False,) * 4, (False,) * 4, (0,) * 4)


def test_charge_stops_at_4v80_and_never_auto_restarts():
    r = Rig(cells=(1.0,) * 4)
    r.cmd("SYNC"), r.cmd("ARM")
    assert r.cmd("CHARGE", 1)[0].endswith("OK,PENDING")       # relay ON first, MOS 50 ms later
    assert r.n.relay and not r.n.charge and r.n.state == "ACTIVE"
    r.settle()
    assert r.n.charge
    r.sample((1.19,) * 4)
    assert r.n.charge
    r.sample((1.2,) * 4)                 # 4.800 V quantizes to 4.7975 V (tap LSB 5.1 mV): still charging
    assert r.n.charge
    r.sample((1.202,) * 4)
    assert not r.n.charge and ("CHARGE_STOP", "PACK_LIMIT") in r.codes()
    assert r.n.relay                                          # relay opens 50 ms after the MOS
    r.settle()
    assert not r.n.relay and r.n.state == "ARMED"
    for _ in range(10):
        r.sample((1.19,) * 4)
    assert not r.n.charge
    r.sample((1.205,) * 4)
    assert r.cmd("CHARGE", 1)[0].endswith("ERR,LIMIT")


def test_charge_stops_on_single_cell_1v60():
    r = Rig(cells=(1.0,) * 4)
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("CHARGE", 1), r.settle()
    r.sample((1.0, 1.605, 1.0, 1.0))
    assert ("CHARGE_STOP", "CELL_LIMIT") in r.codes()


@pytest.mark.parametrize("cells,trip", [((1.27, 1.27, 1.26, 1.26), "PACK_OV"), ((1.0, 1.71, 1.0, 1.0), "CELL_OV")])
def test_overvoltage_trip_latches_and_reset_needs_normal_conditions(cells, trip):
    r = Rig()
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("CHARGE", 1), r.settle()
    r.sample(cells)
    assert r.n.state == "TRIPPED" and P.TRIP_NAMES[r.n.trip] == trip
    r.settle()
    assert not r.n.any_output() and not r.n.relay
    assert r.cmd("ARM")[0].endswith("ERR,TRIPPED")
    assert r.cmd("RESET")[0].endswith("ERR,RESET_BLOCKED")
    r.sample((1.0,) * 4)
    assert r.n.state == "TRIPPED"                       # latch holds until explicit RESET
    assert r.cmd("RESET")[0].endswith("OK,NONE")
    assert r.n.state == "READY" and r.n.trip == 0      # RESET is not ARM


def test_discharge_stops_at_0v35():
    r = Rig(cells=(1.0,) * 4)
    r.cmd("SYNC"), r.cmd("ARM")
    assert r.cmd("DISCHARGE", 1)[0].endswith("OK,PENDING")
    r.settle()
    r.sample((0.5, 0.36, 0.5, 0.5))
    assert r.n.discharge
    r.sample((0.5, 0.35, 0.5, 0.5))
    assert not r.n.discharge and ("DISCHARGE_STOP", "CELL_UNDERVOLTAGE") in r.codes()


def test_heater_soft_stop_temp_invalid_and_over_temp_only_for_valid():
    r = Rig()
    r.sample(temps=(40.0,) * 4)
    r.cmd("SYNC"), r.cmd("ARM")
    assert r.cmd("HEAT", 2, 200)[0].endswith("ERR,CONCURRENCY")   # PWM limit 128
    assert r.cmd("HEAT", 2, 100)[0].endswith("OK,NONE")
    assert r.cmd("HEAT", 3, 50)[0].endswith("ERR,CONCURRENCY")    # one heater at a time
    r.sample(temps=(40.0, 51.5, 40.0, 40.0))
    assert r.n.heat[1] == 100
    r.sample(temps=(40.0, 52.2, 40.0, 40.0))
    assert r.n.heat[1] == 0 and ("HEAT_STOP", "TEMP_SOFT_LIMIT") in r.codes()
    r.cmd("HEAT", 3, 100)
    r.sample(ntc_raw=[600, 600, 1023, 600])               # channel 3 saturated / open
    assert r.n.heat[2] == 0 and ("HEAT_STOP", "TEMP_INVALID") in r.codes()
    # saturated (could be open) channels never cause OVER_TEMP (nothing is on now); a VALID 65 C does
    r.sample(ntc_raw=[1023, 1023, 1023, 1023])
    assert r.n.state != "TRIPPED"
    r.sample(temps=(22.0, 65.0, 22.0, 22.0))
    assert P.TRIP_NAMES[r.n.trip] == "OVER_TEMP"


def test_heartbeat_timeout_5s_only_when_armed():
    r = Rig()
    r.cmd("SYNC")
    for _ in range(40):
        r.sample()
    assert r.n.state == "READY"                         # not armed: no heartbeat trip
    r.cmd("ARM")
    t_arm = r.t
    while r.t - t_arm < 4_800_000:
        r.sample()
    assert r.n.state == "ARMED"
    r.cmd("PING")                                       # refresh
    t_ping = r.t
    while r.n.state != "TRIPPED":
        r.sample()
    assert P.TRIP_NAMES[r.n.trip] == "HEARTBEAT_TIMEOUT"
    assert r.t - t_ping == 5_000_000


def test_break_before_make_conflict_and_deadtime():
    r = Rig()
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("CHARGE", 1), r.settle()
    assert r.cmd("DISCHARGE", 1)[0].endswith("ERR,CONFLICT")
    r.cmd("CHARGE", 0)
    assert r.cmd("DISCHARGE", 1)[0].endswith("ERR,DEADTIME")      # 200 ms dead time
    r.sample()
    assert r.cmd("DISCHARGE", 1)[0].split(",")[2] == "OK"
    assert not (r.n.charge and r.n.discharge)


def test_sequence_rules_duplicate_oldseq_wrap():
    r = Rig()
    r.cmd("SYNC", seq=65534)
    a = r.cmd("ARM", seq=65535)
    dup = r.cmd("ARM", seq=65535)
    assert dup == [a[0]]                                 # byte-identical cached CGA, not re-executed
    assert r.cmd("PING", seq=0)[0] == "CGA,0,OK,NONE"   # wrap 65535 -> 0 is a new command
    assert r.cmd("CHARGE", 1, seq=40000)[0] == "CGA,40000,ERR,OLDSEQ"
    r.cmd("CHARGE", 1, seq=1)
    r.settle()
    assert r.n.charge
    off = r.cmd("OFF", seq=40000)                        # OFF with an old seq still executes
    assert off[0] == "CGA,40000,OK,OLDSEQ" and not r.n.charge


def test_stop_commands_always_accepted_and_trip_off_idempotent():
    r = Rig()
    r.cmd("SYNC")
    assert r.cmd("CHARGE", 0)[0].endswith("OK,ALREADY")
    assert r.cmd("ESR", 3, 0)[0].endswith("OK,ALREADY")
    assert r.cmd("TRIP")[0].endswith("OK,NONE") and r.n.state == "TRIPPED"
    assert r.cmd("TRIP")[0].endswith("OK,NONE")  # firmware: repeated TRIP is idempotent, answers NONE
    assert r.cmd("OFF")[0].split(",")[2] == "OK" and r.n.state == "TRIPPED"


def test_fault_max_duration_and_concurrency():
    r = Rig(max_esr_s=1.0)
    r.cmd("SYNC"), r.cmd("ARM")
    assert r.cmd("ESR", 1, 1)[0].endswith("OK,NONE")
    assert r.cmd("LEAK", 2, 1)[0].endswith("OK,NONE") and r.cmd("LEAK", 3, 1)[0].endswith("OK,NONE")
    assert r.cmd("LEAK", 4, 1)[0].endswith("ERR,CONCURRENCY")      # at most 2 leak cells
    assert r.cmd("ESR", 5, 1)[0].endswith("ERR,BAD_ARGS")
    for _ in range(4):
        r.sample()
    assert r.n.esr[0] and r.n.state == "ACTIVE"
    r.sample()
    assert not r.n.esr[0] and ("ESR_STOP", "TIMEOUT") in r.codes() and r.n.state == "ACTIVE"   # leaks still on


def test_sync_turns_everything_off_and_disarms():
    r = Rig()
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("DISCHARGE", 1), r.settle(), r.cmd("LEAK", 4, 1)
    out = r.cmd("SYNC")
    assert out[0].endswith("OK,NONE") and out[-1].startswith("CGV,")
    assert not r.n.any_output() and r.n.state == "READY"


def test_telemetry_frame_layout_and_logical_masks():
    r = Rig()
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("ESR", 1, 1), r.cmd("LEAK", 4, 1)
    frames = r.n.telemetry(r.t)
    f = P.decode_payload(frames[0]).fields
    assert len(frames[0].split(",")) == 23
    assert f["esrMask"] == 0b0001 and f["leakMask"] == 0b1000 and f["armed"] == 1
    assert f["t1_cC"] == P.SENTINEL and P.temp_quality_code(f["tempQualityMask"], 1) == 1   # 22 C saturates
    s = P.decode_payload(frames[1]).fields
    assert s["state"] == "ACTIVE" and s["seq"] == f["seq"]


def test_controller_protects_with_observations_not_truth():
    """A stuck pack-tap ADC hides the real pack voltage: the controller keeps charging past 4.80 V (truth)."""
    eng = run_scenario({"id": "S-03_obs", "duration_s": 120, "initial_voltage_v": [1.0] * 4,
                        "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True},
                                    {"t_s": 2, "type": "SENSOR_FAULT", "sensor": "TAP", "cell_id": 4,
                                     "fault": "STUCK", "raw": 800}]})
    over = [t for t in eng.truth_w.records if t["v_pack_terminal_v"] > 4.8 and t["modeled_switch_state"]["charge_mos"]]
    assert over, "truth exceeded 4.80 V while the controller (blind to truth) kept charging"
    assert not any(c[1] == "CHARGE_STOP" and c[2] == "PACK_LIMIT" for c in cge_codes(eng))


def test_watchdog_reset_boots_tripped_and_host_resyncs():
    eng = run_scenario({"id": "C-02_wd", "duration_s": 20, "initial_voltage_v": [0.5] * 4,
                        "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True},
                                    {"t_s": 5, "type": "MCU_RESET", "reason": "WATCHDOG"},
                                    {"t_s": 10, "type": "RESET"}, {"t_s": 11, "type": "ARM"}]})
    trips = [t["trip"] for t in eng.qr["counts"]["trips"]]
    assert trips == ["WATCHDOG_RESET"]
    truth = {round(t["t_sim_s"]): t for t in eng.truth_w.records}
    assert truth[4]["modeled_switch_state"]["charge_mos"] and not truth[6]["modeled_switch_state"]["charge_mos"]
    assert eng.nano.state == "ARMED"
    assert eng.qr["counts"]["nano_boots"] == 2


def test_power_gate_requires_harness_map():
    g = Gates.from_flags(mapping_assumed=False, heater_safety_model=True)
    assert g.all_locked()                                 # no map -> POWER/ESR/LEAK/HEAT all locked
    r = Rig(gates=g)
    r.cmd("SYNC")
    assert r.cmd("ARM")[0].endswith("ERR,HARDWARE_LOCKED")
    assert P.lock_names(r.n.lock_mask())[:4] == ["POWER_LOCKED", "ESR_LOCKED", "LEAK_LOCKED", "HEAT_LOCKED"]


def test_ntc_short_refuses_starts_and_trips_running_outputs():
    short = [600, 0, 600, 600]                            # cell 2 NTC shorted (raw 0), others valid
    r = Rig()
    r.cmd("SYNC"), r.cmd("ARM")
    r.sample(ntc_raw=short)
    assert r.n.lock_mask() & P.LOCK_TEMP_SENSOR_FAULT
    for parts in (("CHARGE", 1), ("DISCHARGE", 1), ("ESR", 1, 1), ("LEAK", 1, 1), ("HEAT", 1, 50)):
        assert r.cmd(*parts)[0].endswith("ERR,TEMP_INVALID"), parts
    r.sample(ntc_raw=[1023] * 4)                          # saturated/open only blocks heaters
    assert not r.n.lock_mask() & P.LOCK_TEMP_SENSOR_FAULT
    assert r.cmd("LEAK", 1, 1)[0].endswith("OK,NONE")
    r.sample(ntc_raw=[1023, 1023, 0, 1023])
    assert r.n.state == "TRIPPED" and P.TRIP_NAMES[r.n.trip] == "TEMP_SENSOR_FAULT"
    assert P.TRIP_CODE["TEMP_SENSOR_FAULT"] == 15


def test_ntc_fault_ignored_when_aref_invalid_or_sample_missing():
    r = Rig()
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("LEAK", 1, 1)
    r.n.on_sample(r.t + 200_000, None)                    # missing sample: no TEMP_SENSOR_FAULT decision
    assert r.n.state == "ACTIVE"


def test_charge_no_response_with_disconnected_harness():
    r = Rig(cells=(0.0,) * 4)                             # all taps read 0 V (43k pull-down)
    r.cmd("SYNC")
    assert r.cmd("ARM")[0].endswith("OK,NONE")            # PACK_NEAR_ZERO is only a warning
    r.cmd("CHARGE", 1), r.settle()
    for _ in range(14):
        r.sample((0.0,) * 4)
    assert r.n.charge                                     # < 3 s after MOS on
    for _ in range(2):
        r.sample((0.0,) * 4)
    assert P.TRIP_NAMES[r.n.trip] == "CHARGE_NO_RESPONSE" and P.TRIP_CODE["CHARGE_NO_RESPONSE"] == 13


def test_empty_pack_that_responds_keeps_charging():
    r = Rig(cells=(0.05,) * 4)
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("CHARGE", 1), r.settle()
    v = 0.05
    for _ in range(20):
        v += 0.01
        r.sample((v,) * 4)
    assert r.n.charge and r.n.state == "ACTIVE"


def test_tap_step_while_charging_trips():
    r = Rig(cells=(0.8,) * 4)
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("CHARGE", 1), r.settle()
    r.sample((0.81,) * 4)
    r.sample(taps=[0.0, 0.0, 0.0, 0.0])                   # harness lost while charging
    assert P.TRIP_NAMES[r.n.trip] == "TAP_STEP" and P.TRIP_CODE["TAP_STEP"] == 14


def test_normal_ramp_and_esr_step_are_not_tap_steps():
    r = Rig(cells=(0.8,) * 4)
    r.cmd("SYNC"), r.cmd("ARM"), r.cmd("CHARGE", 1), r.settle()
    r.sample((0.85,) * 4)
    r.sample((0.85, 0.75, 0.85, 0.85))                    # 0.1 V ESR-release-like step at one cell
    assert r.n.state == "ACTIVE"


def test_aref_failure_locks_in_ready_and_saturation_trips_even_idle():
    r = Rig()
    r.n.on_sample(r.t + 200_000, {"raw": [200, 400, 600, 800, 600, 600, 600, 600], "bandgap_raw": 1023})
    assert r.n.state == "LOCKED" and r.n.trip == 0
    r.n.on_sample(r.t + 400_000, adc_for(taps_of((1.0,) * 4)))
    assert r.n.state == "READY"
    r.n.on_sample(r.t + 600_000, adc_for([1.0, 2.0, 3.0, 5.4]))
    assert P.TRIP_NAMES[r.n.trip] == "ADC_SATURATED"


def test_scenario_harness_disconnect_no_response_and_tap_step():
    eng = run_scenario({"id": "S-01_h1", "duration_s": 12, "initial_voltage_v": [0.6] * 4,
                        "actions": [{"t_s": 0, "type": "SENSOR_FAULT", "sensor": "HARNESS", "fault": "DISCONNECT"},
                                    {"t_s": 0, "type": "ARM"}, {"t_s": 2, "type": "CHARGE", "enable": True}]})
    assert [t["trip"] for t in eng.qr["counts"]["trips"]] == ["CHARGE_NO_RESPONSE"]
    tr = {round(t["t_sim_s"]): t for t in eng.truth_w.records}
    assert sum(tr[5]["v_cap_internal_v"]) > sum(tr[2]["v_cap_internal_v"]) + 0.2   # truth did rise
    obs = [r for r in eng.obs_inner.records if 3 <= r["t_sim_s"] <= 5]
    assert all(r["cumulative_tap_voltage_v"][3] == 0.0 for r in obs)               # observation did not
    eng2 = run_scenario({"id": "S-01_h2", "duration_s": 15, "initial_voltage_v": [0.5] * 4,
                         "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True},
                                     {"t_s": 10, "type": "SENSOR_FAULT", "sensor": "HARNESS",
                                      "fault": "DISCONNECT"}]})
    assert [t["trip"] for t in eng2.qr["counts"]["trips"]] == ["TAP_STEP"]


def test_scenario_ntc_short_while_charging_trips_and_locks_are_reported():
    eng = run_scenario({"id": "S-03_s", "duration_s": 15, "initial_voltage_v": [1.0] * 4,
                        "initial_temperature_c": [30.0] * 4, "params": {"ambient_c": 30.0},
                        "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True},
                                    {"t_s": 5, "type": "SENSOR_FAULT", "sensor": "NTC", "cell_id": 2,
                                     "fault": "SHORT"}]})
    assert [t["trip"] for t in eng.qr["counts"]["trips"]] == ["TEMP_SENSOR_FAULT"]
    last = eng.obs_inner.records[-1]
    assert "TEMP_SENSOR_FAULT" in last["controller_locks"] and last["trip_reason"] == "TEMP_SENSOR_FAULT"
    assert last["temperature_quality"][1] == "SHORT_OR_LOW"
    assert last["power_requested"] == {"charge": False, "discharge": False}          # request ended by the trip
    assert last["fault_request_last_ended"]["reason"] == "TRIP"
    assert last["fault_physical_observed"] is None
    mid = [r for r in eng.obs_inner.records if 2 <= r["t_sim_s"] <= 4][0]
    assert mid["power_requested"]["charge"] and mid["fault_commanded"] == {"esr_mask": 0, "leak_mask": 0,
                                                                            "heat": [0, 0, 0, 0]}


# ---- power-on self test (firmware 0.2.0, docs/self_test.md) ---------------------------------------

def self_test_events(r):
    return [e for e in r.n.events if e["code"] == "SELF_TEST"]


def test_power_on_self_test_reports_warnings_and_passes():
    r = Rig()
    (e,) = self_test_events(r)
    assert e["requested"] == 0 and e["reason"] == "WARN"
    assert e["commanded"] == P.STW["NTC_SATURATED"] | P.STW["CAL_NOMINAL"] | P.STW["SIM_OR_BENCH"]
    assert e["millis"] == 400 and r.n.state == "READY"
    locked = Rig(gates=Gates())
    assert self_test_events(locked)[0]["commanded"] & P.STW["HW_LOCKED"]


def test_self_test_failure_latches_until_selftest_passes():
    n = VirtualNano(default_pv(), OPEN_GATES)
    n.boot(0)
    short = [1023, 1023, 0, 1023]   # NTC 3 shorted at power-on
    for k in range(3):
        n.on_sample(k * 200_000, adc_for(taps_of((1.0,) * 4), ntc_raw=short))
    (e,) = [e for e in n.events if e["code"] == "SELF_TEST"]
    assert e["requested"] == P.STF["NTC_FAULT"] and e["reason"] == "FAIL"
    assert n.state == "LOCKED" and n.lock_mask() & P.LOCK_SELF_TEST_FAILED
    assert "SELF_TEST_FAILED" in P.lock_names(n.lock_mask())
    t = 600_000
    assert n.handle_payload(t, P.cgc(1, "SYNC"))[0] == "CGA,1,OK,NONE"
    assert n.handle_payload(t, P.cgc(2, "ARM"))[0] == "CGA,2,ERR,SELF_TEST_FAILED"
    n.on_sample(t, adc_for(taps_of((1.0,) * 4)))   # repaired: still latched
    assert n.state == "LOCKED"
    assert n.handle_payload(t, P.cgc(3, "SELFTEST"))[0] == "CGA,3,OK,PENDING"
    assert n.state == "SELF_TEST"
    assert n.handle_payload(t, P.cgc(4, "ARM"))[0] == "CGA,4,ERR,SELF_TEST_FAILED"   # firmware order
    for k in range(1, 4):
        n.on_sample(t + k * 200_000, adc_for(taps_of((1.0,) * 4)))
    assert [e["reason"] for e in n.events if e["code"] == "SELF_TEST"] == ["FAIL", "WARN"]
    assert n.state == "READY" and not n.lock_mask() & P.LOCK_SELF_TEST_FAILED
    assert n.handle_payload(t + 800_000, P.cgc(5, "ARM"))[0] == "CGA,5,OK,NONE"
    assert n.handle_payload(t + 800_000, P.cgc(6, "SELFTEST"))[0] == "CGA,6,ERR,BAD_STATE"


def test_self_test_detects_unstable_taps_and_reports_reset_cause():
    n = VirtualNano(default_pv(), OPEN_GATES)
    n.boot(0)
    for k, v in enumerate((1.0, 1.1, 1.0)):   # tap 1 moves ~100 mV at rest: loose contact
        n.on_sample(k * 200_000, adc_for(taps_of((v, 1.0, 1.0, 1.0))))
    assert [e for e in n.events if e["code"] == "SELF_TEST"][0]["requested"] == P.STF["ADC_UNSTABLE"]
    w = VirtualNano(default_pv(), OPEN_GATES)
    w.boot(0, "WATCHDOG")
    for k in range(3):
        w.on_sample(k * 200_000, adc_for(taps_of((1.0,) * 4)))
    codes = [(e["code"], e["reason"]) for e in w.events]
    assert codes[-3:] == [("SELF_TEST", "FAIL"), ("TRIP", "WATCHDOG_RESET"), ("STATE", "TRIPPED")]
    assert w.post_fail == 0   # the reset cause is reported, the trip latch handles it
