import json
from pathlib import Path

summary = json.loads((Path(__file__).resolve().parents[1] / "results" / "summary.json").read_text(encoding="utf-8"))
print("window", summary["chosen_window_s"])
print("align", summary["dataset"]["alignment"])
print("protocol", summary["dataset"]["protocol_length"])
print("missing", summary["reproduction_missing"])
print("A winner", summary["experiment_a_winner"])
a = summary["experiment_a_test"]
print("A test", a["accuracy"], a["macro_f1"], a["none_false_alarms"], a["none_support"], a["n"])
for label, item in a["per_class"].items():
    print(" A", label, item)
print(" A labels", a["label_recall"])
print("B winner", summary["experiment_b_winner"])
b = summary["experiment_b_test"]
print("B test", b["accuracy"], b["macro_f1"], b["none_false_alarms"], b["none_support"], b["n"])
for label, item in b["per_class"].items():
    print(" B", label, item)
print(" B labels", b["label_recall"])
print("B on single", summary["b_winner_on_single_test"]["accuracy"], summary["b_winner_on_single_test"]["macro_f1"], summary["b_winner_on_single_test"]["none_false_alarms"])
print("seeds", summary["extra_trees_val_seeds"])
print("persistence", summary["persistence_val"])
for row in summary["window_comparison_val"]:
    print("W", row["window_s"], row["val"]["macro_f1"], row["val"]["none_false_alarms"])
for row in summary["experiment_b_val"]:
    print("Bv", row["name"], row["val"]["macro_f1"], row["val"]["accuracy"], row["val"]["none_false_alarms"])
for row in summary["experiment_a_val"]:
    print("Av", row["name"], row["val"]["macro_f1"], row["val"]["accuracy"], row["val"]["none_false_alarms"])
print("events", summary["dataset"]["fault_events_usable"], summary["dataset"]["fault_events_assigned"])
