import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cycles_audit_matches_the_published_table():
    audit = json.loads((ROOT / "results" / "rul" / "audit.json").read_text(encoding="utf-8"))
    assert audit["n_rows"] == 1129887
    assert audit["n_cells"] == 113
    assert audit["cells_reached_eol_85"] == 86
    assert audit["cells_censored"] == 27
    assert audit["raw_rar_opened"] is False


def test_extra_trees_passes_the_predeclared_gate():
    selection = json.loads((ROOT / "results" / "rul" / "selection.json").read_text(encoding="utf-8"))
    challengers = json.loads((ROOT / "results" / "rul" / "challengers.json").read_text(encoding="utf-8"))
    chosen = challengers[selection["r3_adopted"]]
    assert chosen["mae_cycles"] < selection["reproduced_gpr_cell_mae"]
    assert chosen["batch_mae_cycles"] <= selection["reproduced_gpr_batch_mae"] * 1.10
    assert chosen["censored_early_eol_rate"] <= selection["reproduced_gpr_early_eol_rate"] + 0.01


def test_new_fault_networks_were_not_adopted():
    selection = json.loads((ROOT / "results" / "fault" / "selection.json").read_text(encoding="utf-8"))
    assert selection["beats_saved_baseline_on_inner_holdout"] is False
    assert selection["test_scored"] is False
