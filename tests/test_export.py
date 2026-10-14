# Author: Yongho Ahn <nanhosoft@gmail.com>
"""CSV / Parquet export, calibration stub, topology mapping and CLI wiring."""
import json
import subprocess
import sys

import pytest
from conftest import ROOT

from cg_sim import topology as T
from cg_sim.calibration import calibrate
from cg_sim.cli import main
from cg_sim.export import export_dataset, read_jsonl


def test_csv_export_files_and_manifest(demo_dataset, tmp_path):
    man = export_dataset(demo_dataset, "csv", "run_id", tmp_path, log=lambda *_: None)
    assert man["format"] == "csv"
    assert any(k.startswith("sensor_only/") for k in man["files"])
    assert any(k.startswith("sensor_plus_control/") for k in man["files"])
    assert (tmp_path / "export_manifest.json").exists()
    total = sum(v for k, v in man["files"].items() if k.startswith("sensor_only/"))
    n_obs = sum(1 for p in demo_dataset.glob("*/observations.jsonl") for _ in read_jsonl(p))
    assert total == n_obs


def test_parquet_export_or_graceful_skip(demo_dataset, tmp_path):
    pa = pytest.importorskip("pyarrow")
    man = export_dataset(demo_dataset, "parquet", "run_id", tmp_path, log=lambda *_: None)
    assert man["format"] == "parquet"
    import pyarrow.parquet as pq
    f = next(k for k in man["files"] if k.startswith("sensor_only/"))
    t = pq.read_table(tmp_path / f)
    assert t.num_rows == man["files"][f] and "target_class" in t.column_names
    assert pa is not None


def test_calibration_stub_refuses_calibrated_for_synthetic_and_fits_tau(tmp_path):
    from cg_sim.scenario import expand_runs, load_config
    from cg_sim.scheduler import generate_dataset
    cfg = load_config(ROOT / "examples" / "example_scenarios.yaml")
    runs = expand_runs(cfg, ["N-01_rest_bleed"])
    generate_dataset(runs, tmp_path / "ds", emit_uart=False, log=lambda *_: None)
    rep = calibrate([tmp_path / "ds"], tmp_path / "cal")
    assert rep["calibrated_label_allowed"] is False and "synthetic" in rep["refusal_reason"]
    assert rep["parameter_overrides"]["capacitance_f"]["source_level"] == "MODEL_ASSUMPTION"
    for tau in rep["results"]["tau_bleed_s"]:
        assert tau == pytest.approx(5000.0, rel=0.03)
    # relabelled as measured (test only): CALIBRATED becomes possible, with data hash + report
    obs = tmp_path / "ds" / runs[0].run_id / "observations.jsonl"
    fake = tmp_path / "measured.jsonl"
    with open(fake, "w") as fh:
        for r in read_jsonl(obs):
            r.update(source="measured_normal", hardware_revision="test", firmware_version="0.1.0", raw_log_ref="x")
            fh.write(json.dumps(r) + "\n")
    rep2 = calibrate([fake], tmp_path / "cal2")
    o = rep2["parameter_overrides"]["capacitance_f"]
    assert o["source_level"] == "CALIBRATED" and o["calibration_data_sha256"] == rep2["data_sha256"]
    assert (tmp_path / "cal2" / "calibration_report.json").exists()


def test_hc595_mapping_is_reversed_and_roundtrips():
    assert [(m.cell_id, m.esr_595_bit, m.leak_595_bit) for m in T.CELL_MAP] == [(1, 3, 7), (2, 2, 6), (3, 1, 5),
                                                                                  (4, 0, 4)]
    assert [m.tap_adc for m in T.CELL_MAP] == ["A0", "A1", "A2", "A3"]
    assert [m.ntc_adc for m in T.CELL_MAP] == ["A4", "A5", "A6", "A7"]
    assert [m.heater_pin for m in T.CELL_MAP] == ["D5", "D11", "D6", "D3"]
    assert T.logical_to_hc595(0b0001, 0) == 1 << 3
    assert T.logical_to_hc595(0, 0b0001) == 1 << 7
    assert T.logical_to_hc595(0b1000, 0b1000) == (1 << 0) | (1 << 4)
    for esr in range(16):
        for leak in range(16):
            assert T.hc595_to_logical(T.logical_to_hc595(esr, leak)) == (esr, leak)
    assert T.PHYSICAL_HARNESS_VERIFIED is False
    with pytest.raises(ValueError):
        T.cell(5)


def test_cli_refuses_device_paths_and_module_entry_point(tmp_path):
    with pytest.raises(SystemExit):
        main(["generate", "--config", str(ROOT / "examples" / "small_demo.yaml"), "--out", "/dev/ttyUSB0"])
    out = subprocess.run([sys.executable, "-m", "cg_sim", "validate-config", "--config",
                          str(ROOT / "examples" / "small_demo.yaml")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0 and "VALID" in out.stdout
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: cg_sim_config_v1\nseed: 1\nscenarios:\n  - {id: N-01_x, duration_s: 5, "
                   "actions: [{t_s: 1, type: FLY}]}\n")
    assert main(["validate-config", "--config", str(bad)]) == 2


def test_report_charts_render_svg(demo_dataset, tmp_path):
    from cg_sim.report import make_report_charts
    made = make_report_charts(demo_dataset, tmp_path)
    assert {"normal_charge.svg", "esr_step.svg", "heat_ntc.svg", "uart_gaps.svg"} <= set(made)
    svg = (tmp_path / "uart_gaps.svg").read_text()
    assert svg.startswith("<svg") and svg.count("<polyline") >= 3      # gaps split the observed line
