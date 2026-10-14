# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Data contracts: JSON Schemas, provenance rules and invariants (spec 7 / 11.2)."""
import filecmp
import json

import pytest
from conftest import ROOT

from cg_sim.export import read_jsonl
from cg_sim.parameters import Param, ParameterError, ParamSet
from cg_sim.validation import validate_dataset, validator


def test_package_schemas_identical_to_repo_schemas():
    for f in (ROOT / "schemas").glob("*.json"):
        assert filecmp.cmp(f, ROOT / "cg_sim" / "schemas" / f.name, shallow=False), f.name


def test_example_normalized_sample_validates():
    rec = json.loads((ROOT / "examples" / "example_normalized_sample.json").read_text())
    assert not list(validator("normalized_sample_v1.schema.json").iter_errors(rec))


def test_schema_rejects_physically_verified_synthetic():
    rec = json.loads((ROOT / "examples" / "example_normalized_sample.json").read_text())
    rec["physical_fault_verified"] = True
    assert list(validator("normalized_sample_v1.schema.json").iter_errors(rec))
    rec = json.loads((ROOT / "examples" / "example_normalized_sample.json").read_text())
    del rec["config_hash"]                              # synthetic requires generator_version/seed/config_hash
    assert list(validator("normalized_sample_v1.schema.json").iter_errors(rec))


def test_generated_records_validate_against_all_schemas(demo_dataset):
    obs_v = validator("normalized_sample_v1.schema.json")
    ev_v = validator("fault_event_v1.schema.json")
    tr_v = validator("truth_record_v1.schema.json")
    man_v = validator("run_manifest_v1.schema.json")
    runs = sorted(p.parent for p in demo_dataset.glob("*/manifest.json"))
    assert len(runs) == 9
    for rd in runs:
        assert not list(man_v.iter_errors(json.loads((rd / "manifest.json").read_text())))
        for r in read_jsonl(rd / "observations.jsonl"):
            assert not list(obs_v.iter_errors(r))
            assert r["source"] == "synthetic" and r["physical_fault_verified"] is False
            assert r["physical_harness_verified"] is False and r["calibration_id"] is None
        for r in read_jsonl(rd / "events.jsonl"):
            assert not list(ev_v.iter_errors(r))
        for r in read_jsonl(rd / "truth.jsonl"):
            assert not list(tr_v.iter_errors(r))


def test_validate_dataset_semantic_checks_pass(demo_dataset):
    res = validate_dataset(demo_dataset)
    failed = [(r["run_id"], c) for r in res["results"] for c in r["checks"] if c["status"] == "FAIL"]
    assert res["status"] == "PASS", failed
    names = {c["check"] for c in res["results"][0]["checks"]}
    for must in ("event_causality", "labels_only_from_applied", "energy_conservation", "nano_samples_5hz",
                 "observation_count_1hz", "no_truth_fields_in_observations", "null_semantics_no_zero_fill",
                 "ina219_join_uses_no_future_samples", "uart_log_frames", "heater_not_in_cell_current_path"):
        assert must in names


def test_validate_dataset_detects_tampering(demo_dataset, tmp_path):
    import shutil
    src = demo_dataset / "N-03_demo_normal_discharge__r00"
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    lines = (dst / "observations.jsonl").read_text().splitlines()
    rec = json.loads(lines[3])
    rec["v_cap_internal_v"] = [1, 1, 1, 1]               # truth leak
    rec["physical_fault_verified"] = True
    lines[3] = json.dumps(rec)
    (dst / "observations.jsonl").write_text("\n".join(lines) + "\n")
    res = validate_dataset(dst)
    failed = {c["check"] for c in res["results"][0]["checks"] if c["status"] == "FAIL"}
    assert {"file_hashes_match_manifest", "no_truth_fields_in_observations",
            "invariant_source_synthetic_and_unverified"} <= failed


def test_calibrated_requires_hash_and_report():
    with pytest.raises(ParameterError):
        Param("capacitance_f", [5.0] * 4, "F", "CALIBRATED", "fit", per_cell=True)
    with pytest.raises(ParameterError):
        Param("capacitance_f", [5.0] * 4, "F", "CALIBRATED", "fit", per_cell=True, calibration_run_id="x",
              calibration_data_sha256="not-a-hash", calibration_report="r.json")
    p = Param("capacitance_f", [5.0] * 4, "F", "CALIBRATED", "fit", per_cell=True, calibration_run_id="cal-1",
              calibration_data_sha256="a" * 64, calibration_report="r.json")
    assert p.to_dict()["calibration_data_sha256"] == "a" * 64
    ps = ParamSet()
    with pytest.raises(ParameterError):
        ps.override("capacitance_f", {"value": 4.9, "source_level": "CALIBRATED"})


def test_every_parameter_has_provenance():
    ps = ParamSet()
    for name, p in ps.table.items():
        d = p.to_dict()
        assert set(d) >= {"value", "unit", "source_level", "source_note"}, name
        assert d["source_level"] in ("NETLIST", "INTENT", "DATASHEET", "MODEL_ASSUMPTION")
        assert d["source_note"]
    assert ps.table["bleed_resistance_ohm"].source_level == "NETLIST"
    assert ps.table["charge_resistance_ohm"].source_level == "INTENT"
    assert ps.table["g_opto"].source_level == "MODEL_ASSUMPTION"
