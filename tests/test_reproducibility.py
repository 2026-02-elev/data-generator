# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Deterministic replay, stable seed derivation and config-hash sensitivity (spec 8.2 / 10 / 11.3)."""
import copy
import json

from conftest import DEMO

from cg_sim.scenario import derive_seed, expand_runs, load_config
from cg_sim.scheduler import generate_dataset

SUBSET = ["F-01_demo_esr_cell2", "C-01_demo_uart_errors", "S-01_demo_adc_anomaly"]


def _gen(cfg, out, only=None):
    runs = expand_runs(cfg, only)
    generate_dataset(runs, out, emit_uart=True, log=lambda *_: None)
    return {r.run_id: json.loads((out / r.run_id / "manifest.json").read_text()) for r in runs}


def _strip(man):
    m = dict(man)
    m.pop("operational")
    return m


def test_same_seed_and_config_give_identical_content(tmp_path):
    cfg = load_config(DEMO)
    a = _gen(cfg, tmp_path / "a", SUBSET)
    b = _gen(copy.deepcopy(cfg), tmp_path / "b", SUBSET)
    for rid in a:
        assert a[rid]["content_hash"] == b[rid]["content_hash"]
        assert _strip(a[rid]) == _strip(b[rid])
        for f in ("truth.jsonl", "observations.jsonl", "events.jsonl", "nano_uart.log", "quality_report.json"):
            assert (tmp_path / "a" / rid / f).read_bytes() == (tmp_path / "b" / rid / f).read_bytes()


def test_wall_clock_only_in_operational_section(tmp_path):
    man = _gen(load_config(DEMO), tmp_path, ["N-03_demo_normal_discharge"])
    m = man["N-03_demo_normal_discharge__r00"]
    assert "wall_clock_utc" in json.dumps(m["operational"])
    assert "wall_clock" not in json.dumps(_strip(m))


def test_seed_derivation_is_order_independent():
    cfg = load_config(DEMO)
    fwd = {r.run_id: (r.run_seed, r.config_hash) for r in expand_runs(cfg)}
    rev_cfg = copy.deepcopy(cfg)
    rev_cfg["scenarios"] = list(reversed(rev_cfg["scenarios"]))
    rev = {r.run_id: (r.run_seed, r.config_hash) for r in expand_runs(rev_cfg)}
    assert {k: v[0] for k, v in fwd.items()} == {k: v[0] for k, v in rev.items()}
    assert derive_seed(1, "x", 0) != derive_seed(1, "x", 1) != derive_seed(2, "x", 0)


def test_subset_generation_matches_full_generation(tmp_path, demo_dataset):
    man = _gen(load_config(DEMO), tmp_path, ["C-01_demo_uart_errors"])
    full = json.loads((demo_dataset / "C-01_demo_uart_errors__r00" / "manifest.json").read_text())
    assert man["C-01_demo_uart_errors__r00"]["content_hash"] == full["content_hash"]


def test_config_change_changes_hash_and_content(tmp_path):
    cfg = load_config(DEMO)
    a = _gen(cfg, tmp_path / "a", ["F-01_demo_esr_cell2"])
    cfg2 = copy.deepcopy(cfg)
    cfg2["model"]["basic_esr_ohm"] = 0.06
    b = _gen(cfg2, tmp_path / "b", ["F-01_demo_esr_cell2"])
    rid = "F-01_demo_esr_cell2__r00"
    assert a[rid]["config_hash"] != b[rid]["config_hash"]
    assert a[rid]["content_hash"] != b[rid]["content_hash"]
    cfg3 = copy.deepcopy(cfg)
    cfg3["seed"] = 1
    c = _gen(cfg3, tmp_path / "c", ["F-01_demo_esr_cell2"])
    assert c[rid]["seeds"]["run_seed"] != a[rid]["seeds"]["run_seed"]
    assert c[rid]["content_hash"] != a[rid]["content_hash"]


def test_incomplete_run_is_marked_incomplete(tmp_path, monkeypatch):
    import pytest
    from cg_sim import scheduler
    run = expand_runs(load_config(DEMO), ["N-03_demo_normal_discharge"])[0]

    def boom(self, t_us, payload):
        if t_us > 5_000_000:
            raise RuntimeError("simulated crash")
        return orig(self, t_us, payload)
    orig = scheduler.Engine._on_sample
    monkeypatch.setattr(scheduler.Engine, "_on_sample", boom)
    with pytest.raises(RuntimeError):
        scheduler.run_one(run, tmp_path)
    man = json.loads((tmp_path / run.run_id / "manifest.json").read_text())
    assert man["status"] == "incomplete"
    assert 4.9 < man["last_success_t_sim_s"] <= 5.2
