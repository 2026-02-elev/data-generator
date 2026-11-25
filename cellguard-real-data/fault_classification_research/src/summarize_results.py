"""Print the numbers the reports need. Not a performance claim by itself."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
a = json.loads((root / "experiment_a" / "final_selection.json").read_text(encoding="utf-8"))
b = json.loads((root / "experiment_b" / "final_selection.json").read_text(encoding="utf-8"))
audit = json.loads((root / "dataset_audit.json").read_text(encoding="utf-8"))
by = {row["name"]: row for row in a["results"]}
print("A chosen", a["chosen"])
print("A test", {key: a["test"][key] for key in ("accuracy", "macro_f1", "none_false_alarms", "none_support", "extra_fault_labels")})
for name, test in a["test_of_trained_models"].items():
    val = by[name]["val"]["macro_f1"]
    print(name, round(val, 4), round(test["accuracy"], 4), round(test["macro_f1"], 4), test["none_false_alarms"], test["extra_fault_labels"])
print("A per")
for label, item in a["test"]["per_class"].items():
    print(label, item)
print("B", b["chosen"])
for title, block in (("mc", b["multiclass_test"]), ("ml", b["multilabel_test"])):
    print(title, block["accuracy"], block["macro_f1"], block["none_false_alarms"], block["extra_fault_labels"])
    for label, item in block["per_class"].items():
        print(" ", title, label, item["recall"], item["precision"], item["support"], item["correct"])
    print(" ", title, "label", block["label_recall"])
print("single subset", b["single_fault_subset_of_winner"]["accuracy"], b["single_fault_subset_of_winner"]["macro_f1"], b["single_fault_subset_of_winner"]["none_false_alarms"])
for label, item in b["single_fault_subset_of_winner"]["per_class"].items():
    print(" single", label, item["recall"], item["support"], item["correct"])
print("labels", b["label_metrics"])
print("pulses", audit["train_mean_loaded_pulses"])
print("shapes", audit["distribution"]["class_by_shape"])
print("cells", audit["distribution"]["class_by_cell_group"])
print("mc winner", b["multiclass_val_winner"], "ml winner", b["multilabel_val_winner"])
