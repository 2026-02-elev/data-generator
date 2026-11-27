"""Write the V4 reports and figures from the executed result files."""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
HIST = ROOT.parent / "cellguard-real-data"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def f3(value):
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def pair_f1(row):
    precision, recall = row.get("precision"), row.get("recall")
    if not precision or not recall:
        return 0.0 if row.get("support") else None
    return 2 * precision * recall / (precision + recall)


def alarm(summary):
    return summary.get("none_episodes_with_false_alarm")


def write(name: str, text: str):
    path = REPORTS / name
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def per_rows(summary):
    rows = []
    for name, row in summary["per_class"].items():
        rows.append([name, row["support"], f3(row["precision"]), f3(row["recall"]), f3(pair_f1(row))])
    return rows


def integrated_row(name, summary, protocol):
    return [
        name, summary["episodes"], f3(summary["episode_accuracy"]), f3(summary["episode_macro_f1"]),
        alarm(summary), summary["false_alarms"], protocol,
    ]


def bar(path, labels, series, ylabel, title, note):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    offset = np.arange(len(labels))
    width = 0.8 / max(len(series), 1)
    for index, (name, values) in enumerate(series.items()):
        ax.bar(offset + index * width, values, width, label=name)
    ax.set_xticks(offset + width * (len(series) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(series) > 1:
        ax.legend()
    ax.text(0.0, -0.22, note, transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def heatmap(path, summary, title):
    matrix = np.asarray(summary["confusion"], dtype=float)
    labels = summary["classes"]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Commanded label")
    ax.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def historical():
    rows = []
    v1 = HIST / "fault_classification_research" / "reports" / "FINAL_COMPARISON_REPORT.md"
    v2 = HIST / "fault_classification_research_v2" / "results" / "summary.json"
    v3 = HIST / "fault_classification_research_v3" / "results" / "test" / "finalist_summary.json"
    frozen = HIST / "fault_classification_research_v3" / "results" / "test" / "frozen_summary.json"
    if v2.exists():
        payload = load(v2)
        test = payload.get("experiment_a_test") or {}
        rows.append(["V2 single HGB", "REFERENCE_ONLY", "causal window, not the team edge replay", test.get("n"), f3(test.get("accuracy")), f3(test.get("macro_f1")), f"{test.get('none_false_alarms')}/{test.get('none_support')}"])
        compound = payload.get("experiment_b_test") or {}
        rows.append(["V2 compound LightGBM file", "REFERENCE_ONLY", "V2 summary experiment_b_test", compound.get("n"), f3(compound.get("accuracy")), f3(compound.get("macro_f1")), f"{compound.get('none_false_alarms')}/{compound.get('none_support')}"])
    if v3.exists():
        for row in load(v3)["rows"]:
            if row["role"] != "best_f1":
                continue
            rows.append([f"V3 {row['experiment_id']}", "REFERENCE_ONLY", "V3 10 s F3 protocol", row["n"], f3(row["accuracy"]), f3(row["macro_f1"]), f"{row['none_false_alarms']}/{row['none_support']}"])
    if frozen.exists():
        for row in load(frozen)["rows"]:
            rows.append(["V3 frozen sticky-3", "REFERENCE_ONLY", "rescore, not a new model", row["n"], f3(row["accuracy"]), f3(row["macro_f1"]), f"{row['none_false_alarms']}/{row['none_support']}"])
    rows.append(["V1 prefix-20", "REFERENCE_ONLY", str(v1.relative_to(ROOT.parent)) if v1.exists() else "missing", "—", "see V1 report", "see V1 report", "see V1 report"])
    return rows


def main():
    metrics = load(RESULTS / "metrics_all.json")
    status = load(RESULTS / "experiment_status.json")
    baseline = load(RESULTS / "baseline_manifest.json")
    split = load(RESULTS / "split_manifest.json")
    features = load(RESULTS / "feature_manifest.json")
    leakage = load(RESULTS / "leakage_audit.json")
    selection = load(RESULTS / "selection.json")
    bootstrap = load(RESULTS / "paired_bootstrap.json") if (RESULTS / "paired_bootstrap.json").exists() else {}
    single = metrics["validation_integrated"]
    test = metrics["test_integrated"]
    channel = metrics["test_classifier_channel"]
    recommendation = metrics["recommendation"]
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    names_s = ["A0", "A1"]
    names_m = ["B0", "B1", "B2"]
    bar(
        FIGURES / "single_macro_f1.png", names_s,
        {"validation": [single[name]["episode_macro_f1"] or 0 for name in names_s],
         "test": [test[name]["episode_macro_f1"] or 0 for name in names_s]},
        "Episode macro F1", "Single-label integrated macro F1",
        "Same reconstructed edge stack. NONE and single-fault episodes only.",
    )
    bar(
        FIGURES / "multi_exact_match.png", names_m,
        {"validation": [single[name]["episode_accuracy"] or 0 for name in names_m],
         "test": [test[name]["episode_accuracy"] or 0 for name in names_m]},
        "Exact match", "Multilabel integrated exact match",
        "Direct comparison on the reconstructed edge replay.",
    )
    bar(
        FIGURES / "multi_macro_f1.png", names_m,
        {"validation": [single[name]["episode_macro_f1"] or 0 for name in names_m],
         "test": [test[name]["episode_macro_f1"] or 0 for name in names_m]},
        "8-class macro F1", "Multilabel integrated 8-class macro F1",
        "Selection used validation only.",
    )
    frozen_multi = selection["multi_validation_winner"]
    bit_names = ["ESR", "LEAK", "HEAT"]
    bit_summary = test[frozen_multi]["by_type"]
    bar(
        FIGURES / "fault_prf.png", bit_names,
        {"recall": [bit_summary[name]["recall"] or 0 for name in bit_names]},
        "Recall", f"Integrated fault recall ({frozen_multi}, test)",
        "Cell and time slack follow the pinned edge scorer. Commanded injections.",
    )
    classes = test[frozen_multi]["classes"]
    bar(
        FIGURES / "combination_recall.png", classes,
        {"recall": [test[frozen_multi]["per_class"][name]["recall"] or 0 for name in classes]},
        "Recall", f"Combination recall ({frozen_multi}, test)",
        "Direct comparison protocol. HEAT+LEAK and ESR+HEAT+LEAK are the pinned scorer names.",
    )
    esr_names = names_m
    bar(
        FIGURES / "esr_leak_prf.png", esr_names,
        {
            "precision": [test[name]["per_class"]["ESR+LEAK"]["precision"] or 0 for name in esr_names],
            "recall": [test[name]["per_class"]["ESR+LEAK"]["recall"] or 0 for name in esr_names],
            "f1": [pair_f1(test[name]["per_class"]["ESR+LEAK"]) or 0 for name in esr_names],
        },
        "Score", "ESR+LEAK precision, recall, and F1",
        "Test, after the validation model was frozen. Not used to retune.",
    )
    bar(
        FIGURES / "normal_false_alarms.png", names_s + names_m,
        {"false-alarm episodes": [
            int(str(alarm(test[name])).split("/")[0]) for name in names_s + names_m
        ]},
        "NONE episodes with a false alarm", "Normal false alarms on test",
        "Integrated replay. Counts are episodes, not windows.",
    )
    heatmap(FIGURES / "confusion_single.png", test[selection["single_validation_winner"]], "Single-label integrated test confusion")
    heatmap(FIGURES / "confusion_multi.png", test[frozen_multi], "Multilabel integrated test confusion")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(["B0", "B1", "B2"], [test[name]["episode_macro_f1"] or 0 for name in names_m])
    ax.set_ylabel("8-class macro F1")
    ax.set_title("V4 direct multilabel result")
    ax.text(0.0, -0.28, "V1-V3 use different windows and scorers, so they are not drawn on this axis. See FINAL_COMPARISON.md. Those studies are REFERENCE_ONLY.", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "v1_v4_reference.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.set_axis_off()
    ax.set_title("Controlled replacement")
    ax.text(0.05, 0.55, "Frozen: residual + EWMA, temperature score,\nload ESR, 17-d cell features, 3-window confirm,\nleak/heat report filter, episode scorer\n\nReplaced: classifier head only\nA0/B0 team MLP, A1 HGB+logistic,\nB1 LightGBM, B2 hard-negative LightGBM", fontsize=10, family="monospace")
    fig.tight_layout()
    fig.savefig(FIGURES / "control_structure.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    disk = shutil.disk_usage(ROOT)
    esr_path = RESULTS / "error_analysis" / "esr_leak_cases.csv"
    esr_rows = list(csv.DictReader(esr_path.open(encoding="utf-8"))) if esr_path.exists() else []
    esr_only = [row for row in esr_rows if row["truth"] == "ESR+LEAK"]
    triple = [row for row in esr_rows if row["truth"] == "ESR+HEAT+LEAK"]

    def count_pred(rows, name):
        return sum(1 for row in rows if row["prediction"] == name)

    published = ""
    pinned = os.environ.get("MLOPS_PINNED_ROOT")
    if pinned:
        doc = Path(pinned) / "docs" / "results" / "2026-11-23_fault_dataset.md"
        if doc.exists():
            published = "\n".join(doc.read_text(encoding="utf-8").splitlines()[54:110])

    single_lines = [integrated_row(name, test[name], "integrated test, single episodes") for name in names_s]
    multi_lines = [integrated_row(name, test[name], "integrated test, all episodes") for name in names_m]
    val_single = [integrated_row(name, single[name], "integrated validation") for name in names_s]
    val_multi = [integrated_row(name, single[name], "integrated validation") for name in names_m]

    write("BASELINE_AUDIT.md", f"""
# 기준 시스템 감사

기준 저장소는 `origin/main` `{baseline['sha']}`이다. `feature/multiclass`는 이 연구의 부모 브랜치이고, `feature/ai-models`는 이 실측 고장 분류 태스크가 아니다. 핀은 실험 전에 고정했다.

원본 저장 가중치는 핀한 트리에서 찾지 못했다. 파일 목록: `{baseline['weight_files_in_pinned_tree']}`입니다. 저장 가중치 평가는 **BLOCKED**다. 잔차, 부하 ESR, softmax MLP, 다중 라벨 MLP는 같은 학습 코드와 이 데이터로 다시 맞춘 **RECONSTRUCTED_BASELINE**이다. 재학습 모델을 원본 저장 모델이라고 부르지 않는다.

분류기 입력은 셀마다 17개다. 순서는 `z_mean`, `z_std`, `z_min`, `z_max`, `rest_slope_mv_s`, `has_rest`, `load_offset_mv`, `has_load`, `max_jump_mv`, `temp_dev_c`, `temp_valid`, `temp_rise_c`, `frac_charge`, `frac_discharge`, `v_mean`, `abs_current_a`, `current_valid`이다. 창은 20샘플, 이동은 1샘플, 최소 경과 5샘플이다. 전류가 없으면 `abs_current_a=0`, `current_valid=0`이다. z는 재학습한 잔차 계수로 계산했고 0으로 채우지 않았다.

엣지 재생은 잔차 3연속, 분류기 leak/heat만 3창 연속, 단일 라벨 확률 0.6, 부하 ESR 1회와 셀당 60초 억제를 그대로 쓴다. 에피소드 점수는 핀한 `edge_replay.summarize`다. 클래스 문자열은 정렬 규칙에 따라 `HEAT+LEAK`, `ESR+HEAT+LEAK`이다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.

구성 파일 해시:

{table(["file", "sha256"], [[name, digest] for name, digest in baseline["file_sha256"].items()])}
""")

    write("DATASET_AUDIT.md", f"""
# 데이터 감사

에피소드 {split['episodes']}개, 분할 {split['by_split']}, 단일 고장과 정상 {split['single_counts']}이다. 클래스 수는 {split['by_class']}이다.

이전 연구의 zip SHA-256은 `{split['zip_comparison']['previous_study_zip_sha256']}`이다. 이번 컨테이너 SHA-256은 `{split['zip_comparison']['current_zip_sha256']}`이다. 컨테이너 해시는 다르다. 레코드 수, 클래스 수, 분할 수, 그리고 V3 예측 파일에 있는 에피소드 ID의 클래스는 이전 감사와 같다. 바이트 단위로 같은 파일이라고 말하지 않는다.

단일 라벨 학습과 평가는 NONE, ESR, LEAK, HEAT 에피소드만 쓴다. 다중 라벨은 8개 조합 전체를 쓴다. 복합 고장만 따로 학습하지 않는다. 팩 라벨을 특정 셀에 할당하지 않고, 데이터에 있는 셀별 `label_multi`를 쓴다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다. 이 test 분할은 이전 연구와 팀 문서에서 이미 사용되었다.
""")

    write("SINGLE_LABEL_RESULTS.md", f"""
# 단일 라벨 결과

A0는 팀 softmax MLP 구조와 `fit_mlp`를 정상 및 단일 고장 에피소드에서 재학습한 기준선이다. A1은 같은 셀 특징에 맞춘 HGB(`max_iter=60`, `max_depth=6`)와 균형 로지스틱의 확률 평균이다. 이전 32차원 또는 44차원 가중치는 연결하지 않았다.

선정은 검증 통합 에피소드 macro F1이다. 선택된 모델은 `{selection['single_validation_winner']}`이다. 테스트 채택 상태는 `{recommendation['single_status']}`이고 유지 모델은 `{recommendation['single']}`이다.

## 검증, 통합 시스템

{table(["model", "episodes", "accuracy", "macro F1", "NONE false alarms", "false alarms", "protocol"], val_single)}

## 테스트, 통합 시스템

{table(["model", "episodes", "accuracy", "macro F1", "NONE false alarms", "false alarms", "protocol"], single_lines)}

## 테스트, 분류기 채널만

잔차와 부하 ESR을 끈 상태다. 분류기는 여전히 leak와 heat만 보고한다.

{table(["model", "episodes", "accuracy", "macro F1", "NONE false alarms", "false alarms", "protocol"], [integrated_row(name, channel[name], "classifier channel") for name in names_s])}

## 창 단위 분류기

{table(["model", "split", "n", "accuracy", "macro F1", "weighted F1"], [
    [name, split_name, metrics["window_single"][split_name][name]["n"], f3(metrics["window_single"][split_name][name]["accuracy"]), f3(metrics["window_single"][split_name][name]["macro_f1"]), f3(metrics["window_single"][split_name][name]["weighted_f1"])]
    for split_name in ("val", "test") for name in names_s
])}

테스트 창에서 ESR 지원 개수는 {metrics['window_single']['test']['A0']['per_class']['ESR']['support']}이다. 핀한 창 필터는 라벨이 최소 5샘플 동안 같아야 창을 남긴다. ESR 라벨은 부하 측정 시점에만 켜지므로 이 필터를 통과한 ESR 창이 없다. 따라서 단일 라벨 분류기는 ESR을 학습하지 못했고, 통합 점수의 ESR 탐지는 고정된 부하 ESR 판정에서 나온다. 창 단위 macro F1은 지원이 없는 ESR 클래스를 0으로 포함한다.

테스트 혼동행렬은 선정 모델 `{selection['single_validation_winner']}`의 통합 결과다.

{table(["class", "support", "precision", "recall", "F1"], per_rows(test[selection["single_validation_winner"]]))}

추론 시간은 개발 PC에서 창 하나당 초이며 Raspberry Pi 실측이 아니다.

{table(["model", "seconds per window"], [[name, f"{metrics['inference_seconds_per_window_pc'][name]:.6g}"] for name in names_s])}

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.
""")

    write("MULTI_LABEL_RESULTS.md", f"""
# 다중 라벨 결과

B0는 팀 다중 라벨 MLP를 재학습한 기준선이다. B1은 비트별 LightGBM이다. B2는 훈련 에피소드의 그룹 OOF로만 고른 hard negative를 가중치 3으로 다시 학습한 LightGBM이다. 검증과 테스트의 오경보는 학습에 넣지 않았다.

임계값은 검증 에피소드 재생의 macro F1로 leak와 heat만 골랐다. 고른 값은 `{selection['thresholds']}`이다. 검증 승자는 `{selection['multi_validation_winner']}`이다. 테스트 채택 상태는 `{recommendation['multi_status']}`이고 유지 모델은 `{recommendation['multi']}`이다.

아래 표의 수치는 이번 실행 결과다. 2026-11-23 문서의 80.0%, 0.739, 0/27, ESR+LEAK 27.3%는 원본 저장 모델을 이 실행에서 재현한 값이 아니므로 별도 참고 열로만 둔다.

## 검증

{table(["model", "episodes", "exact match", "8-class macro F1", "NONE false alarms", "false alarms", "protocol"], val_multi)}

## 테스트

{table(["model", "episodes", "exact match", "8-class macro F1", "NONE false alarms", "false alarms", "protocol"], multi_lines)}

## 분류기 채널

{table(["model", "episodes", "exact match", "8-class macro F1", "NONE false alarms", "false alarms", "protocol"], [integrated_row(name, channel[name], "classifier channel") for name in names_m])}

## 창 단위

{table(["model", "split", "exact match", "micro F1", "macro F1", "Hamming", "Jaccard"], [
    [name, split_name, f3(metrics["window_multi"][split_name][name]["exact_match"]), f3(metrics["window_multi"][split_name][name]["micro_f1"]), f3(metrics["window_multi"][split_name][name]["macro_f1"]), f3(metrics["window_multi"][split_name][name]["hamming_loss"]), f3(metrics["window_multi"][split_name][name]["jaccard"])]
    for split_name in ("val", "test") for name in names_m
])}

비트별 테스트 탐지율은 통합 재생의 셀 일치 탐지다.

{table(["model", "ESR recall", "LEAK recall", "HEAT recall", "median ESR s", "median LEAK s", "median HEAT s"], [
    [name, f3(test[name]["by_type"]["ESR"]["recall"]), f3(test[name]["by_type"]["LEAK"]["recall"]), f3(test[name]["by_type"]["HEAT"]["recall"]), test[name]["by_type"]["ESR"]["median_latency_s"], test[name]["by_type"]["LEAK"]["median_latency_s"], test[name]["by_type"]["HEAT"]["median_latency_s"]]
    for name in names_m
])}

`{frozen_multi}` 테스트 조합별 점수:

{table(["class", "support", "precision", "recall", "F1"], per_rows(test[frozen_multi]))}

## 문서 참고값, 이번 실행 결과가 아님

```
{published}
```

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.
""")

    write("ESR_LEAK_ERROR_ANALYSIS.md", f"""
# ESR+LEAK 오류 분석

분석 모델은 검증에서 얼린 `{frozen_multi}`의 테스트 예측이다. 이 표로 모델을 다시 학습하거나 임계값을 바꾸지 않았다.

ESR+LEAK 에피소드 {len(esr_only)}개 중 정확 분류 {count_pred(esr_only, "ESR+LEAK")}개, ESR 단독 {count_pred(esr_only, "ESR")}개, LEAK 단독 {count_pred(esr_only, "LEAK")}개, NONE {count_pred(esr_only, "NONE")}개, 그 밖 {len(esr_only) - count_pred(esr_only, "ESR+LEAK") - count_pred(esr_only, "ESR") - count_pred(esr_only, "LEAK") - count_pred(esr_only, "NONE")}개다.

3중 고장 에피소드 {len(triple)}개 중 정확 분류 {count_pred(triple, "ESR+HEAT+LEAK")}개다.

정밀도와 재현율, F1을 함께 본다. 재현율만 오른 모델은 채택하지 않았다.

{table(["model", "precision", "recall", "F1", "support"], [
    [name, f3(test[name]["per_class"]["ESR+LEAK"]["precision"]), f3(test[name]["per_class"]["ESR+LEAK"]["recall"]), f3(pair_f1(test[name]["per_class"]["ESR+LEAK"])), test[name]["per_class"]["ESR+LEAK"]["support"]]
    for name in names_m
])}

사례 파일은 `results/error_analysis/esr_leak_cases.csv`이다. 정상 오경보는 `results/error_analysis/normal_false_alarms.csv`이다. 기울기와 부하 전압 차는 그 에피소드의 분류 창 평균이고, 확률은 그 창들의 최댓값이다. 라벨은 명령 주입이다.
""")

    write("MLOPS_COMPATIBILITY.md", f"""
# MLOps 호환

팀 단일 라벨 출력은 `probs`, `label`, `labels`, `classifier_type=single_label`, `probs_layout=softmax_classes`이다. 다중 라벨은 `classifier_type=multilabel`, `probs_layout=independent_faults`이고 비트 순서는 esr, leak, heat이다. 어댑터 테스트가 이 키를 확인한다.

연구 어댑터는 운영 서버와 모델 레지스트리에 연결하지 않았다. `ML_model`의 `release/cellguard-final-models`와 main은 수정하지 않았다.

LightGBM과 scikit-learn이 Raspberry Pi Zero 2 WH에서 실행되는지는 이 개발 PC에서 확인하지 않았다. 기록한 추론 시간은 개발 PC 측정이다.

{table(["file", "bytes"], [[name, size] for name, size in sorted(metrics["model_bytes"].items())])}
""")

    write("REPRODUCIBILITY.md", f"""
# 재현

기준 SHA `{baseline['sha']}`와 구성 파일 해시는 `results/baseline_manifest.json`에 있다. 데이터 컨테이너 해시와 이전 연구 해시의 차이는 `results/split_manifest.json`에 있다. 시드는 0이다.

잔차와 부하 ESR 학습 함수는 내부적으로 테스트 지표를 계산한다. 그 값은 읽지 않았고 모델 선택에 쓰지 않았다. 계수와 임계값은 훈련과 검증만 사용한다. 분류기 선택 결과 `results/selection.json`을 테스트 재생 전에 저장했다.

캐시된 재생이 핀한 `edge_replay.replay`와 한 검증 에피소드에서 같은 경보를 내는 것을 실행 중에 확인했다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.
""")

    direct_delta = []
    for name in names_m:
        base = test["B0"]
        other = test[name]
        direct_delta.append([
            name,
            f3((other["episode_accuracy"] or 0) - (base["episode_accuracy"] or 0)),
            f3((other["episode_macro_f1"] or 0) - (base["episode_macro_f1"] or 0)),
            f3(pair_f1(other["per_class"]["ESR+LEAK"]) - (pair_f1(base["per_class"]["ESR+LEAK"]) or 0)),
            f"{alarm(other)} vs {alarm(base)}",
        ])

    write("FINAL_COMPARISON.md", f"""
# 최종 비교

직접 비교는 이번 실행에서 같은 에피소드, 같은 20샘플 창, 같은 17차원 셀 특징, 같은 잔차와 부하 ESR, 같은 엣지 점수 규칙을 쓴 모델만 해당한다. 이전 V1~V3와 2026-11-23 문서 수치는 REFERENCE_ONLY이며 그 차이로 개선율을 계산하지 않는다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.

## 단일 라벨 직접 비교, 테스트

{table(["model", "episodes", "accuracy", "macro F1", "NONE false alarms", "false alarms", "protocol"], single_lines)}

## 다중 라벨 직접 비교, 테스트

{table(["model", "episodes", "exact match", "8-class macro F1", "NONE false alarms", "false alarms", "protocol"], multi_lines)}

## 재학습 기준선 대비 테스트 차이

{table(["model", "exact match delta", "macro F1 delta", "ESR+LEAK F1 delta", "NONE false alarms"], direct_delta)}

paired bootstrap: `{json.dumps(bootstrap, ensure_ascii=False)}`

신뢰구간이 0을 포함하거나 표본이 한 세션에 묶여 있으면 통계적 우월성을 주장하지 않는다.

## 역사적 참고

{table(["study", "comparison", "protocol", "n", "accuracy or exact", "macro F1", "NONE false alarms"], historical())}

V1 보고서의 단일 라벨 선정 Logistic 테스트는 accuracy 0.275, macro F1 0.251, 정상 오경보 16/27이다. 조건은 prefix-20이다. 2026-11-23 문서의 다중 라벨 테스트는 exact match 0.800, macro F1 0.739, 정상 오경보 0/27, ESR+LEAK recall 27.3%이다. 그 값은 원본 저장 모델의 문서 수치이고 이번 재학습 결과가 아니다.
""")

    write("FINAL_CLASSIFICATION_REPORT.md", f"""
# CellGuard 고장 분류 최종 보고

## 1. 배경과 목표

V1부터 V3까지는 특징, 관측 창, 분류 단위가 팀의 통합 엣지 재생과 달랐다. V4는 그 시스템을 고정하고 분류기만 바꿔, 같은 조건에서 성능이 오르는지 한 번 확인한 뒤 고장 분류 모델 탐색을 끝낸다.

## 2. V1~V3

V1은 앞 20개 활성 샘플, V2는 인과 창, V3는 10초 F3 특징과 여러 모델 족이었다. 그 수치는 참고이며 이번 개선율의 분모가 아니다. V3 테스트에서 단일 HGB+로지스틱 macro F1은 0.243, 복합 hard-negative LightGBM의 8-class macro F1은 0.308이었다.

## 3. 이전 연구의 한계

저장 가중치가 없었고, 팩 단위 예측을 셀 분류기에 연결할 수 없었다. 부하 펄스 존재는 ESR 프로토콜과 겹칠 수 있어 분류기 특징으로 쓰지 않았다.

## 4. 팀 기준 시스템

잔차와 온도 점수, 부하 ESR, 17차원 셀 특징, 3창 확정, leak/heat 보고, 에피소드 점수 규칙을 핀한 코드로 유지했다. 원본 가중치는 BLOCKED이고 구성 요소는 RECONSTRUCTED_BASELINE이다. 기준 SHA는 `{baseline['sha']}`이다.

## 5. V4 설계

실험군은 A0, A1, B0, B1, B2뿐이다. 검증에서 모델을 고르고 테스트를 한 번 봤다. 테스트 게이트에 실패하면 다음 후보로 바꾸지 않고 팀 분류기를 유지한다.

## 6. 데이터와 평가

에피소드 {split['episodes']}개, 분할 {split['by_split']}이다. 단일 라벨 평가 에피소드는 {split['single_counts']}이다. 창 수는 단일 {features['single_windows']}, 다중 {features['multi_windows']}이다. 라벨은 명령 주입이다.

## 7. 단일 라벨

검증 승자 `{selection['single_validation_winner']}`, 테스트 상태 `{recommendation['single_status']}`, 추천 `{recommendation['single']}`이다. 테스트 macro F1은 A0 {f3(test['A0']['episode_macro_f1'])}, A1 {f3(test['A1']['episode_macro_f1'])}이다.

## 8. 다중 라벨

검증 승자 `{selection['multi_validation_winner']}`, 테스트 상태 `{recommendation['multi_status']}`, 추천 `{recommendation['multi']}`이다. 테스트 exact match는 B0 {f3(test['B0']['episode_accuracy'])}, B1 {f3(test['B1']['episode_accuracy'])}, B2 {f3(test['B2']['episode_accuracy'])}이다. 8-class macro F1은 B0 {f3(test['B0']['episode_macro_f1'])}, B1 {f3(test['B1']['episode_macro_f1'])}, B2 {f3(test['B2']['episode_macro_f1'])}이다. B1의 테스트 macro F1이 B0보다 높아도 검증에서 고른 모델은 B2이고, 그 모델이 테스트 게이트를 통과하지 못했으므로 다음 후보로 바꾸지 않는다. B1과 B2의 ESR+LEAK 재현율은 모두 B0보다 낮다.

## 9. ESR+LEAK

테스트 지원 개수는 B0 {test['B0']['per_class']['ESR+LEAK']['support']}이다. F1은 B0 {f3(pair_f1(test['B0']['per_class']['ESR+LEAK']))}, B1 {f3(pair_f1(test['B1']['per_class']['ESR+LEAK']))}, B2 {f3(pair_f1(test['B2']['per_class']['ESR+LEAK']))}이다. 정밀도와 재현율을 함께 봤고, 분석 뒤에 재학습하지 않았다.

## 10. 기준선 대비 변화

직접 비교의 차이는 FINAL_COMPARISON.md에 있다. 문서의 0.739와 이번 재학습 결과를 빼서 개선율로 쓰지 않는다.

## 11. 채택

단일 라벨 `{recommendation['single']}` ({recommendation['single_status']}). 다중 라벨 `{recommendation['multi']}` ({recommendation['multi_status']}). IMPROVED가 아니면 재학습한 팀 분류기를 유지한다. 새 모델을 운영 서버에 올리지 않는다.

## 12. MLOps

API 키와 비트 순서는 핀한 계약과 같다. 연구 어댑터는 서버에 연결하지 않았다. Pi 실행 시간은 측정하지 않았다.

## 13. 한계

원본 가중치가 없어 문서 수치의 완전 재현은 BLOCKED다. 잔차와 부하 판정도 재학습이다. 전류는 없고 공식 결측 규칙을 썼다. 컨테이너 해시는 이전 zip과 다르지만 에피소드 구성은 이전 감사와 같다. 라벨은 명령 주입이다. 이 test는 새 독립 시험이 아니다.

## 14. 결론

통제 실험을 한 차례 끝냈다. 추가 모델 탐색은 하지 않는다. 실행 상태는 `{status['arms']}`이고 소요 시간은 {status['elapsed_s']}초이다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.
""")

    write("PRESENTATION_SUMMARY.md", f"""
# 발표 요약

## 연구 목표

팀 통합 고장 진단에서 분류기만 교체했을 때 에피소드 판정이 실제로 좋아지는지 확인한다.

## 기존 방식의 한계

이전 실험은 창 길이, 특징, 팩 단위 판정이 팀 엣지 재생과 달랐다. 저장 가중치도 없었다.

## 제안 방식

잔차, 온도 점수, 부하 ESR, 17차원 셀 특징, 연속 판정, 에피소드 점수를 고정한다. 분류기만 팀 MLP, HGB+로지스틱, LightGBM, hard-negative LightGBM으로 바꾼다.

## 핵심 결과

단일 라벨 추천은 `{recommendation['single']}` ({recommendation['single_status']})이다. 다중 라벨 추천은 `{recommendation['multi']}` ({recommendation['multi_status']})이다.

테스트 통합 macro F1은 단일 A0 {f3(test['A0']['episode_macro_f1'])}, A1 {f3(test['A1']['episode_macro_f1'])}이다. 다중 8-class macro F1은 B0 {f3(test['B0']['episode_macro_f1'])}, B1 {f3(test['B1']['episode_macro_f1'])}, B2 {f3(test['B2']['episode_macro_f1'])}이다.

## 팀 모델과의 비교

같은 재학습 시스템 안에서만 직접 비교했다. 2026-11-23 문서의 0.739는 원본 저장 모델의 참고값이다.

## 성능 향상

채택 상태가 IMPROVED인 경우만 교체를 권한다. 현재 단일 `{recommendation['single_status']}`, 다중 `{recommendation['multi_status']}`이다.

## 기술적 기여

같은 특징과 같은 엣지 점수에서 분류기 교체 효과를 분리했다. 원본 가중치가 없을 때의 재학습 기준선을 저장 모델과 구분했다.

## 최종 추천

운영 분류기는 재학습한 팀 모델을 유지한다. 단일 `{recommendation['single']}`, 다중 `{recommendation['multi']}`. 서버 배포는 하지 않는다.

## 한계와 결론

라벨은 명령 주입이다. Pi 시간은 측정하지 않았다. 고장 분류 모델 탐색은 여기서 종료한다.
""")

    write("MODEL_LIMITS.md", f"""
# 모델 한계

- 라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.
- 원본 서버 가중치 평가는 BLOCKED다.
- 잔차와 부하 ESR도 재학습이다. 문서의 80%와 0.739를 이번 수치로 쓰지 않는다.
- 전류는 관측하지 않았고 공식 결측 규칙만 썼다.
- 분류기는 부하 펄스 유무를 입력으로 받지 않는다. 펄스 분포는 `results/leakage_audit.json`에 있다.
- 엣지는 분류기에서 leak와 heat만 보고, ESR은 부하 판정이 맡는다.
- 단일 라벨 모델은 복합 고장을 한 클래스로 표현하지 못한다.
- hard negative는 훈련 에피소드 안에서만 골랐다.
- 개발 PC 추론 시간은 Raspberry Pi 실측이 아니다.
- 연구 어댑터는 운영 서버에 연결하지 않았다.
""")

    write("EXPERIMENT_STATUS.md", f"""
# 실험 상태

| 실험 | 상태 |
| --- | --- |
| A0 Team Softmax MLP, reconstructed | {status['arms']['A0']} |
| A1 HGB + logistic | {status['arms']['A1']} |
| B0 Team multilabel MLP, reconstructed | {status['arms']['B0']} |
| B1 multilabel LightGBM | {status['arms']['B1']} |
| B2 hard-negative LightGBM | {status['arms']['B2']} |
| 원본 저장 가중치 | {status['original_weight_evaluation']} |
| 재학습 기준선 | {status['reconstructed_baseline']} |

단일 라벨 결론: {recommendation['single_status']}. 다중 라벨 결론: {recommendation['multi_status']}.

소요 {status['elapsed_s']}초. 디스크 여유 {disk.free} 바이트. 이 값은 보고서 생성 시점이다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.
""")

    (ROOT / "README.md").write_text(f"""
# CellGuard classification V4

팀 `origin/main` `{baseline['sha']}`의 엣지 재생을 고정하고 분류기만 교체한 마지막 통제 실험이다.

원본 저장 가중치는 없다. 잔차, 부하 ESR, 팀 MLP는 같은 코드로 다시 맞춘 RECONSTRUCTED_BASELINE이다. 라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.

데이터 zip은 저장소에 넣지 않는다. 실행에는 `CELLGUARD_FAULT_ZIP`과 `MLOPS_PINNED_ROOT`가 필요하다. 핀한 팀 소스는 이 저장소에 복사하지 않는다.

단일 라벨 추천: `{recommendation['single']}` ({recommendation['single_status']}).
다중 라벨 추천: `{recommendation['multi']}` ({recommendation['multi_status']}).

보고서는 `reports/`에 있다.
""".strip() + "\n", encoding="utf-8")
    print("reports written", flush=True)


if __name__ == "__main__":
    main()
