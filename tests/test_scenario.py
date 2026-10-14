# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Scenario DSL strict validation, coverage of the required families and fault-event semantics."""
import copy

import pytest
from conftest import DEMO, FULL, base_cfg, run_scenario

from cg_sim.scenario import REQUIRED_FAMILIES, ConfigError, expand_runs, load_config, load_yaml_text, validate_config


def _errors(scenario, **cfg_over):
    cfg = base_cfg(**cfg_over)
    cfg["scenarios"] = [scenario]
    return validate_config(cfg)


def test_example_configs_valid_and_cover_all_families():
    full = expand_runs(load_config(FULL))
    assert set(REQUIRED_FAMILIES) <= {r.family for r in full}
    assert expand_runs(load_config(DEMO))


def test_yaml_off_is_a_string_not_false():
    assert load_yaml_text("type: OFF\nx: yes\ny: true") == {"type": "OFF", "x": "yes", "y": True}


@pytest.mark.parametrize("scenario,needle", [
    ({"id": "N-01_a", "duration_s": 10, "actions": [{"t_s": 1, "type": "EXPLODE"}]}, "unknown action type"),
    ({"id": "F-01_a", "duration_s": 10, "actions": [{"t_s": 1, "type": "ESR", "cell_id": 5, "enable": True}]},
     "cell_id: 5 > 4"),
    ({"id": "F-01_b", "duration_s": 10, "actions": [{"t_s": 11, "type": "ARM"}]}, "t_s: 11 > 10"),
    ({"id": "F-01_c", "duration_s": 10, "actions": [{"t_s": 5, "type": "LEAK", "cell_id": 1, "enable": True,
                                                    "duration_s": 6}]}, "beyond scenario duration"),
    ({"id": "F-04_a", "duration_s": 10, "actions": [{"t_s": 1, "type": "HEAT", "cell_id": 1, "pwm": 10}]},
     "HEAT is LOCKED"),
    ({"id": "N-02_a", "duration_s": 10, "initial_voltage_v": [1.7, 1, 1, 1]}, "above normal per-cell limit"),
    ({"id": "N-02_b", "duration_s": 10, "params": {"normal_stop_pack_v": 5.0}}, "only allowed in simulation_only_boundary"),
    ({"id": "N-02_c", "duration_s": 10, "actions": [{"t_s": 1, "type": "PARAM", "name": "v_supply_v", "value": 5.6}]},
     "simulation_only_boundary"),
    ({"id": "L-01_a", "duration_s": 10}, "L-01 must use scenario_domain simulation_only_boundary"),
    ({"id": "X-99", "duration_s": 10}, "cannot derive family"),
    ({"id": "N-01_a", "duration_s": 10, "bogus": 1}, "unknown key 'bogus'"),
    ({"id": "F-04_b", "duration_s": 10, "scenario_domain": "simulation_only", "hardware_operable": True},
     "hardware_operable must be false"),
    ({"id": "S-02_a", "duration_s": 10, "actions": [{"t_s": 1, "type": "SENSOR_FAULT", "sensor": "TAP",
                                                    "cell_id": 1, "fault": "SHORT"}]}, "not valid for sensor TAP"),
    ({"id": "N-01_b", "duration_s": 10, "params": {"no_such_param": 1}}, "unknown parameter"),
    ({"id": "N-01_c", "duration_s": 10, "initial_voltage_v": [3.0, 0, 0, 0],
      "scenario_domain": "simulation_only_boundary", "hardware_operable": False}, "2.7V cell rating"),
])
def test_invalid_scenarios_rejected_with_clear_errors(scenario, needle):
    errs = _errors(scenario)
    assert errs and any(needle in e for e in errs), errs


def test_global_safety_flags_enforced():
    errs = validate_config(base_cfg(runtime={"enable_real_uart": True},
                                    scenarios=[{"id": "N-01_a", "duration_s": 5}]))
    assert any("enable_real_uart" in e for e in errs)
    errs = validate_config(base_cfg(runtime={"physical_harness_verified": True},
                                    scenarios=[{"id": "N-01_a", "duration_s": 5}]))
    assert any("physical_harness_verified" in e for e in errs)
    errs = validate_config(base_cfg(sample_period_s=0.1, scenarios=[{"id": "N-01_a", "duration_s": 5}]))
    assert any("5 Hz" in e for e in errs)
    cfg = base_cfg(scenarios=[{"id": "N-01_a", "duration_s": 5}, {"id": "N-01_a", "duration_s": 5}])
    assert any("duplicate scenario id" in e for e in validate_config(cfg))
    with pytest.raises(ConfigError):
        expand_runs(base_cfg(scenarios=[{"id": "N-01_a", "duration_s": 5}]), only=["nope"])


def test_repeats_and_param_sampling_recorded():
    cfg = load_config(FULL)
    runs = {r.run_id: r for r in expand_runs(cfg, ["F-06_parameter_variation", "N-05_repeated_sessions"])}
    f0, f1 = runs["F-06_parameter_variation__r00"], runs["F-06_parameter_variation__r01"]
    assert f0.sampled_params["capacitance_f"] != f1.sampled_params["capacitance_f"]
    assert f0.params.table["capacitance_f"].source_level == "MODEL_ASSUMPTION"
    assert "sampled once per run" in f0.params.table["capacitance_f"].source_note
    assert f0.class_label == "normal"                      # variation is not a fault label
    n = [runs[f"N-05_repeated_sessions__r0{i}"] for i in range(3)]
    assert len({r.param_group for r in n}) == 1             # same virtual cell set
    assert len({tuple(r.pv["initial_voltage_v"]) for r in n}) == 3


def test_fault_triple_requested_commanded_applied_released_with_delays():
    eng = run_scenario({"id": "F-01_t", "duration_s": 20, "initial_voltage_v": [1.2] * 4,
                        "params": {"esr_relay_delay_s": 0.05},
                        "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "DISCHARGE", "enable": True},
                                    {"t_s": 3, "type": "ESR", "cell_id": 2, "enable": True, "duration_s": 4}]})
    ev = [e for e in eng.events_w.records if e["fault_type"] == "ESR"]
    seq = [e["event_type"] for e in ev]
    assert seq[:5] == ["REQUESTED", "COMMANDED", "APPLIED", "OBSERVABLE", "REQUESTED"]
    t = {e["event_type"]: e["t_sim_s"] for e in ev if e["event_type"] in ("COMMANDED", "APPLIED")}
    assert ev[2]["t_sim_s"] - ev[1]["t_sim_s"] == pytest.approx(0.05)
    rel = [e for e in ev if e["event_type"] == "RELEASED"][0]
    assert rel["duration_s"] == pytest.approx(4.0, abs=0.01)
    assert all(e["physical_fault_verified"] is False for e in eng.events_w.records)
    assert t


def test_requested_but_not_applied_is_not_a_positive_label():
    eng = run_scenario({"id": "F-01_stuck", "duration_s": 10, "initial_voltage_v": [1.2] * 4,
                        "params": {"esr_relay_stuck": ["none", "open", "none", "none"]},
                        "actions": [{"t_s": 0, "type": "ARM"},
                                    {"t_s": 2, "type": "ESR", "cell_id": 2, "enable": True}]})
    types = [e["event_type"] for e in eng.events_w.records if e["fault_type"] == "ESR"]
    assert "COMMANDED" in types and "APPLIED" not in types
    assert all(t["target_esr_mask"] == 0 for t in eng.truth_w.records)
    obs = [r for r in eng.obs_inner.records if r["t_sim_s"] > 3]
    assert all(r["esr_command_mask"] == 0b0010 for r in obs)          # commanded ...
    assert all(r["fault_modeled_applied"] is None for r in obs)       # ... but not applied
    assert eng.qr["observation_quality"]["label_requested_not_applied_rate"] > 0.5


def test_esr_at_rest_is_not_observable():
    eng = run_scenario({"id": "F-01_rest", "duration_s": 10, "initial_voltage_v": [1.2] * 4,
                        "actions": [{"t_s": 0, "type": "ARM"},
                                    {"t_s": 2, "type": "ESR", "cell_id": 1, "enable": True}]})
    types = [e["event_type"] for e in eng.events_w.records if e["fault_type"] == "ESR"]
    assert "APPLIED" in types and "OBSERVABLE" not in types


def test_transition_window_marks_ambiguous_labels():
    eng = run_scenario({"id": "F-03_amb", "duration_s": 12, "initial_voltage_v": [1.2] * 4,
                        "actions": [{"t_s": 0, "type": "ARM"},
                                    {"t_s": 5, "type": "LEAK", "cell_id": 1, "enable": True}]})
    amb = {round(t["t_sim_s"]): t["label_ambiguous"] for t in eng.truth_w.records}
    assert amb[2] is False and amb[5] is True and amb[6] is True and amb[9] is False


def test_demo_copy_is_not_mutated_by_expansion():
    cfg = load_config(DEMO)
    before = copy.deepcopy(cfg)
    expand_runs(cfg)
    assert cfg == before
