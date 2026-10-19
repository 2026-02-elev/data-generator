# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Truth / label leakage guards and group splitting (spec 2 / 7.2 / 9.3 / 11.3)."""
import ast
import csv
import json

from conftest import ROOT

from cg_sim.export import CONTROL, FEATURE_SETS, NEVER_FEATURES, export_dataset, read_jsonl
from cg_sim.validation import TRUTH_ONLY_FIELDS


def test_observations_contain_no_truth_fields(demo_dataset):
    for rd in sorted(p.parent for p in demo_dataset.glob("*/manifest.json")):
        for r in read_jsonl(rd / "observations.jsonl"):
            assert not (TRUTH_ONLY_FIELDS & set(r))
            assert not any(k.startswith(("target_", "truth")) for k in r)


def test_controller_module_cannot_see_truth():
    """The virtual Nano only imports protocol/sensor conversion code, never the plant or truth state."""
    tree = ast.parse((ROOT / "cg_sim" / "controller.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(a.name for a in node.names)
    assert not imported & {"electrical", "state", "scheduler", "Plant", "thermal"}


def test_feature_sets_exclude_labels_and_sensor_only_excludes_commands():
    assert not set(FEATURE_SETS["sensor_only"]) & set(CONTROL)
    for fs in FEATURE_SETS.values():
        assert not any(c.startswith("target_") for c in fs)
        assert not set(fs) & {"fault_requested", "fault_modeled_applied", "label_ambiguous"}
    assert {"fault_requested", "fault_modeled_applied"} <= NEVER_FEATURES


def test_export_group_split_and_dataset_configs(demo_dataset, tmp_path):
    man = export_dataset(demo_dataset, "csv", "run_id", tmp_path, log=lambda *_: None)
    run_split = {}
    for name in man["files"]:
        fs, sp = name.split("/")
        with open(tmp_path / name, newline="") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            assert run_split.setdefault(row["run_id"], sp.replace(".csv", "")) == sp.replace(".csv", "")
        header = rows[0].keys() if rows else []
        if fs == "sensor_only":
            assert not set(header) & set(CONTROL)
    assert sum(len(v) for v in man["splits"].values()) == len(set(run_split))
    for dc in ("balanced_training", "deployment_like_prevalence"):
        assert man["dataset_configs"][dc]["class_counts"]
    # each class is kept with probability n_min / n_class (hash per sample), so the kept count is
    # binomial around n_min: allow 3 standard deviations (the demo's counts are small)
    natural = man["class_counts_natural"]
    for sp, counts in man["dataset_configs"]["balanced_training"]["class_counts"].items():
        nat = {k: v for k, v in natural[sp].items() if k != "unlabelled"}
        n_min = min(nat.values())
        for cls, kept in counts.items():
            q = n_min / nat[cls]
            assert abs(kept - n_min) <= 3 * (nat[cls] * q * (1 - q)) ** 0.5 + 1, (sp, cls, kept, n_min)


def test_param_group_split_keeps_repeats_together(tmp_path):
    from cg_sim.scenario import expand_runs, load_config
    from cg_sim.scheduler import generate_dataset
    cfg = load_config(ROOT / "examples" / "example_scenarios.yaml")
    for sc in cfg["scenarios"]:
        sc["duration_s"] = min(sc["duration_s"], 20)
        sc["actions"] = [a for a in sc.get("actions", []) if a["t_s"] + a.get("duration_s", 0) <= 20]
    runs = expand_runs(cfg, ["N-05_repeated_sessions", "N-03_normal_discharge"])
    generate_dataset(runs, tmp_path / "ds", emit_uart=False, log=lambda *_: None)
    man = export_dataset(tmp_path / "ds", "csv", "param_group", tmp_path / "ex", log=lambda *_: None)
    groups = {}
    for sp, rids in man["splits"].items():
        for rid in rids:
            groups.setdefault(rid.split("__")[0], set()).add(sp)
    assert len(groups["N-05_repeated_sessions"]) == 1
    m = [json.loads((tmp_path / "ds" / r.run_id / "manifest.json").read_text()) for r in runs]
    assert len({x["seeds"]["param_group"] for x in m if x["scenario_id"] == "N-05_repeated_sessions"}) == 1


def test_boundary_runs_excluded_from_export_by_default(tmp_path):
    from cg_sim.scenario import expand_runs, load_config
    from cg_sim.scheduler import generate_dataset
    runs = expand_runs(load_config(ROOT / "examples" / "example_scenarios.yaml"),
                       ["L-01b_cell_ov_boundary", "N-03_normal_discharge"])
    generate_dataset(runs, tmp_path / "ds", emit_uart=False, log=lambda *_: None)
    man = export_dataset(tmp_path / "ds", "csv", "run_id", tmp_path / "ex", log=lambda *_: None)
    assert [e["run_id"] for e in man["excluded_runs"]] == ["L-01b_cell_ov_boundary__r00"]
    man2 = export_dataset(tmp_path / "ds", "csv", "run_id", tmp_path / "ex2", include_boundary=True,
                          log=lambda *_: None)
    assert "held_out_boundary" in man2["splits"]
