import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_adoption_rules_were_declared_with_the_v1_thresholds():
    config = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    assert config["raw_rar_opened"] is False
    assert config["v1_et_cell_mae"] == 591.5
    assert config["false_alarm_cap"] == 0.016
    assert "591.5" in config["rul_adopt_rule"]
    assert "0.016" in config["fault_adopt_rule"]
    assert config["search_budget"]["extra_trees_configs"] == 12


def test_saved_rul_results_obey_the_declared_gate():
    path = ROOT / "results" / "rul" / "selection.json"
    if not path.exists():
        return
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection["passes_predeclared_rule"]:
        row = selection["candidate_outer"]
        interval = selection["interval_outer"]
        assert row["cell_mae"] < 591.5
        assert row["batch_mae"] <= 701.8
        assert row["early"] <= 0.034
        assert interval["coverage_95"] >= 0.949
        assert interval["mean_width"] <= 4951
    else:
        assert selection["recommended"] == "extra_trees_v1"


def test_fault_selection_does_not_score_the_old_test():
    path = ROOT / "results" / "fault" / "selection.json"
    if not path.exists():
        return
    selection = json.loads(path.read_text(encoding="utf-8"))
    assert selection["test_scored"] is False


def test_cycles_cache_is_not_the_raw_table():
    audit = ROOT / "results" / "rul" / "audit.json"
    if not audit.exists():
        return
    payload = json.loads(audit.read_text(encoding="utf-8"))
    assert payload["raw_rar_opened"] is False
    assert payload["n_cells"] == 113
    assert payload["observed_rows"] < 5000
