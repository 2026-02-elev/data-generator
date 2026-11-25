"""Figures for the prefix-20 study. Test panels are descriptive; selection used validation only."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def bars(path: Path, labels, series: dict[str, list[float]], title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(labels))
    width = 0.8 / max(len(series), 1)
    for index, (name, values) in enumerate(series.items()):
        ax.bar(x + index * width, values, width, label=name)
    ax.set_xticks(x + width * (len(series) - 1) / 2, labels, rotation=75, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    a_rows = [row for row in read_csv(RES / "experiment_a" / "model_comparison.csv") if row["status"] == "COMPLETED"]
    b_rows = [row for row in read_csv(RES / "experiment_b" / "model_comparison.csv") if row["status"] == "COMPLETED"]
    labels_a = [row["model"] for row in a_rows]
    bars(
        FIG / "experiment_a_macro_f1.png",
        labels_a,
        {
            "validation": [float(row["val_macro_f1"]) for row in a_rows],
            "test after selection": [float(row["test_macro_f1"]) for row in a_rows],
        },
        "Experiment A macro F1, first 20 active samples",
        "macro F1",
    )
    bars(
        FIG / "experiment_a_accuracy.png",
        labels_a,
        {
            "validation": [float(row["val_accuracy"]) for row in a_rows],
            "test after selection": [float(row["test_accuracy"]) for row in a_rows],
        },
        "Experiment A accuracy, first 20 active samples",
        "accuracy",
    )
    chosen_a = json.loads((RES / "experiment_a" / "final_selection.json").read_text(encoding="utf-8"))
    per = chosen_a["test"]["per_class"]
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(per)
    ax.bar(names, [per[name]["recall"] for name in names])
    ax.set_ylim(0, 1)
    ax.set_title(f"Experiment A test recall ({chosen_a['chosen']})")
    ax.set_ylabel("recall")
    fig.tight_layout()
    fig.savefig(FIG / "experiment_a_class_recall.png", dpi=120)
    plt.close(fig)

    labels_b = [row["model"] for row in b_rows]
    bars(
        FIG / "experiment_b_macro_f1.png",
        labels_b,
        {
            "validation": [float(row["val_macro_f1"]) for row in b_rows],
            "test after selection": [float(row["test_macro_f1"]) for row in b_rows],
        },
        "Experiment B 8-class macro F1, first 20 active samples",
        "macro F1",
    )
    b = json.loads((RES / "experiment_b" / "final_selection.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 4))
    metrics = ["accuracy", "macro_f1"]
    x = np.arange(len(metrics))
    ax.bar(x - 0.2, [b["multiclass_test"][key] for key in metrics], 0.4, label=b["multiclass_val_winner"])
    ax.bar(x + 0.2, [b["multilabel_test"][key] for key in metrics], 0.4, label=b["multilabel_val_winner"])
    ax.set_xticks(x, ["exact match", "8-class macro F1"])
    ax.set_title("Validation winners, test scores after the choice")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "multiclass_vs_multilabel.png", dpi=120)
    plt.close(fig)

    winner = b["multilabel_test"] if b["chosen"]["family"] == "multilabel" else b["multiclass_test"]
    per_b = winner["per_class"]
    fig, ax = plt.subplots(figsize=(10, 4))
    names = list(per_b)
    ax.bar(names, [per_b[name]["recall"] for name in names])
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=40)
    ax.set_title(f"Experiment B test recall ({b['chosen']['name']})")
    fig.tight_layout()
    fig.savefig(FIG / "experiment_b_class_recall.png", dpi=120)
    plt.close(fig)

    preds = read_csv(RES / "experiment_b" / "episode_predictions.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    for fault, column in (("ESR", "p_ESR"), ("HEAT", "p_HEAT"), ("LEAK", "p_LEAK")):
        scores = np.array([float(row[column]) for row in preds])
        truth = np.array([int(fault in row["truth"].split("+")) if row["truth"] != "NONE" else 0 for row in preds])
        order = np.argsort(-scores)
        truth = truth[order]
        tp = np.cumsum(truth)
        fp = np.cumsum(1 - truth)
        recall = tp / max(truth.sum(), 1)
        precision = tp / np.maximum(tp + fp, 1)
        ax.plot(recall, precision, label=fault)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Test PR from the selected multilabel scores")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fault_pr_curves.png", dpi=120)
    plt.close(fig)

    def heat(path, csv_path, title):
        rows = read_csv(csv_path)
        labels = []
        for row in rows:
            if row["truth"] not in labels:
                labels.append(row["truth"])
        grid = np.zeros((len(labels), len(labels)))
        index = {label: i for i, label in enumerate(labels)}
        for row in rows:
            grid[index[row["truth"]], index[row["prediction"]]] = int(row["count"])
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(grid)
        ax.set_xticks(range(len(labels)), labels, rotation=75, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title)
        fig.colorbar(image)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)

    heat(FIG / "experiment_a_confusion.png", RES / "experiment_a" / "confusion_matrix.csv", "Experiment A test confusion")
    heat(FIG / "experiment_b_confusion.png", RES / "experiment_b" / "confusion_matrix.csv", "Experiment B test confusion")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["published edge replay\n3/11", "prefix-20 selected\n1/11"], [3 / 11, 1 / 11])
    ax.set_ylim(0, 1)
    ax.set_title("ESR+LEAK recall counts are different protocols")
    ax.set_ylabel("recall")
    fig.tight_layout()
    fig.savefig(FIG / "esr_leak_protocol_note.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        ["A selected\nNONE false alarms", "B selected\nNONE false alarms"],
        [chosen_a["test"]["none_false_alarms"], winner["none_false_alarms"]],
    )
    ax.set_title("NONE episodes predicted as a fault")
    fig.tight_layout()
    fig.savefig(FIG / "false_alarms.png", dpi=120)
    plt.close(fig)

    abl = read_csv(RES / "experiment_b" / "feature_ablation.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([row["features"] for row in abl], [float(row["val_macro_f1"]) for row in abl])
    ax.tick_params(axis="x", rotation=30)
    ax.set_title("Validation ablation, 8-class, first 20 active samples")
    ax.set_ylabel("macro F1")
    fig.tight_layout()
    fig.savefig(FIG / "feature_ablation.png", dpi=120)
    plt.close(fig)
    print("figures", len(list(FIG.glob('*.png'))))


if __name__ == "__main__":
    main()
