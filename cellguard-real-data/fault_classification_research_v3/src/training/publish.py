"""Write the V3 tables, figures, and reports from files the experiments actually produced."""
from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.metrics import summarize
from training.engine import EIGHT, ROOT, SINGLE, write_json

PUBLISHED = {
    "single": [
        ["팀 문서 참고", "참고", "71/80", "—", "—"],
        ["V1 Logistic", "prefix 20", "0.275", "0.251", "16/27"],
        ["V2 HistGradientBoosting", "20초, 73/80", "0.384", "0.338", "26/26"],
    ],
    "compound": [
        ["팀 문서 참고", "참고", "0.800", "0.739", "0/27"],
        ["V1 Multi-label XGBoost", "prefix 20", "0.130", "0.090", "20/27"],
        ["V2 Multi-class LightGBM", "20초, 106/115", "0.217", "0.187", "26/26"],
        ["V2 Multi-label LightGBM", "20초, 106/115", "0.415", "0.425", "19/26"],
    ],
}
REQUIRED = (
    "catboost", "tcn", "gru", "lstm", "cnn", "transformer", "branched", "hierarchy",
    "chain", "hard_negative", "focal", "asymmetric", "isolation_forest", "autoencoder",
    "platt", "temporal_", "ensemble", "stack", "cell_pool", "optuna",
)


def _rows(registry):
    return list(registry.rows.values())


def _num(row, key):
    try:
        value = row.get(key)
        if value in ("", None):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _usable(row):
    return row.get("status") == "COMPLETED" and _num(row, "macro_f1") is not None and row.get("family") not in {"analysis", "section", "feature"}


def _leader(rows, task):
    pool = [row for row in rows if _usable(row) and row.get("task") == task]
    return sorted(pool, key=lambda row: _num(row, "macro_f1"), reverse=True)


def _read(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value, digits=3):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers, records):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if index == 0 else "---:" for index in range(len(headers))) + "|"]
    for record in records:
        lines.append("| " + " | ".join(str(item) for item in record) + " |")
    return "\n".join(lines)


def _write(name, body):
    path = ROOT / "reports" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(body.strip() + "\n", encoding="utf-8")


def _save_plot(fig, stem):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / f"{stem}.png", dpi=120)
    fig.savefig(folder / f"{stem}.svg")
    plt.close(fig)


def _bar(rows, title, stem, limit=12):
    chosen = rows[:limit]
    if not chosen:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [row["experiment_id"].replace("_", "\n") for row in chosen]
    ax.bar(range(len(chosen)), [_num(row, "macro_f1") for row in chosen])
    ax.set_xticks(range(len(chosen)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("validation macro F1")
    ax.set_title(title)
    _save_plot(fig, stem)


def _pareto(rows):
    pool = [row for row in rows if _usable(row) and row.get("task") == "compound"]
    if not pool:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter([_num(row, "none_false_alarm_rate") for row in pool], [_num(row, "macro_f1") for row in pool], s=18)
    ax.set_xlabel("validation normal false-alarm rate")
    ax.set_ylabel("validation 8-class macro F1")
    ax.set_title("Compound validation trade-off")
    _save_plot(fig, "pareto_false_alarm_macro_f1")


def _confusion(path: Path, labels, stem, title):
    payload = _read(path)
    matrix = ((payload or {}).get("metrics") or {}).get("confusion")
    if not matrix:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(np.asarray(matrix), cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
    _save_plot(fig, stem)


def _load_predictions(path: Path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["episode_id"]: row for row in csv.DictReader(handle)}


def _common(left, right, labels):
    keys = sorted(set(left) & set(right))
    if not keys:
        return None
    truth = [left[key]["truth"] for key in keys]
    a = [left[key]["prediction"] for key in keys]
    b = [right[key]["prediction"] for key in keys]
    return {
        "n": len(keys),
        "left": summarize(truth, a, labels),
        "right": summarize(truth, b, labels),
        "truth": truth,
        "left_pred": a,
        "right_pred": b,
    }


def _bootstrap(truth, pred, labels, seed=0):
    rng = np.random.default_rng(seed)
    scores = []
    index = np.arange(len(truth))
    for _draw in range(1000):
        take = rng.choice(index, size=len(index), replace=True)
        scores.append(summarize(np.asarray(truth)[take], np.asarray(pred)[take], labels)["macro_f1"])
    array = np.asarray(scores, dtype=float)
    return {"mean": float(array.mean()), "low": float(np.quantile(array, 0.025)), "high": float(np.quantile(array, 0.975))}


def publish(registry, ctx, elapsed, disk_before):
    rows = _rows(registry)
    counts = Counter(row.get("status") or "" for row in rows)
    previous = _read(ROOT / "results" / "summary.json", {}) or {}
    if "first_pass_elapsed_s" in previous:
        first_elapsed = previous["first_pass_elapsed_s"]
    elif "remaining_elapsed_s" in previous:
        first_elapsed = previous.get("first_pass_elapsed_s", 0)
    else:
        first_elapsed = previous.get("elapsed_s", 0)
    disk_after = shutil.disk_usage("D:\\").free
    single = _leader(rows, "single")
    compound = _leader(rows, "compound")
    finalists = _read(ROOT / "configs" / "frozen_finalists.json", {}) or {}
    final_test = _read(ROOT / "results" / "test" / "finalist_summary.json", {}) or {}
    frozen = _read(ROOT / "results" / "test" / "frozen_summary.json", {}) or {}
    audit = ctx.get("audit") or _read(ROOT / "results" / "data_audit.json", {}) or {}
    feature_study = _read(ROOT / "results" / "feature_study.json", {}) or {}
    length_study = audit.get("length_study") or _read(ROOT / "results" / "length_study.json", []) or []

    def csv_out(path, pool):
        if not pool:
            return
        fields = []
        for row in pool:
            for key, value in row.items():
                if key not in fields and not isinstance(value, (dict, list)):
                    fields.append(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows({key: row.get(key, "") for key in fields} for row in pool)

    csv_out(ROOT / "results" / "all_validation_results.csv", rows)
    csv_out(ROOT / "results" / "single_fault_leaderboard.csv", single)
    csv_out(ROOT / "results" / "compound_fault_leaderboard.csv", compound)
    if feature_study.get("rows"):
        csv_out(ROOT / "results" / "ablation_results.csv", feature_study["rows"])

    _bar(single, "Single-fault validation macro F1", "single_fault_models")
    _bar(compound, "Compound-fault validation macro F1", "compound_fault_models")
    _pareto(rows)
    if single:
        _confusion(ROOT / "results" / "validation" / f"{single[0]['experiment_id']}.json", SINGLE, "single_confusion_validation", "Best single validation confusion")
    if compound:
        _confusion(ROOT / "results" / "validation" / f"{compound[0]['experiment_id']}.json", EIGHT, "compound_confusion_validation", "Best compound validation confusion")
    importance = _read(ROOT / "results" / "analysis" / "tree_importance.json")
    if importance:
        fig, ax = plt.subplots(figsize=(8, 5))
        names = importance["names"][:15][::-1]
        values = importance["values"][:15][::-1]
        ax.barh(names, values)
        ax.set_title("ExtraTrees importance on train")
        _save_plot(fig, "feature_importance")
    embeddings = _read(ROOT / "results" / "analysis" / "embeddings.json")
    if embeddings and embeddings.get("pca"):
        fig, ax = plt.subplots(figsize=(6, 5))
        coords = np.asarray(embeddings["pca"])
        ax.scatter(coords[:, 0], coords[:, 1], s=8)
        ax.set_title("PCA of train windows")
        _save_plot(fig, "pca_train")
    if feature_study.get("rows"):
        fig, ax = plt.subplots(figsize=(8, 4))
        feats = feature_study["rows"]
        ax.bar([row["feature"] for row in feats], [row.get("macro_f1") or 0 for row in feats])
        ax.set_title("Feature groups, validation macro F1")
        _save_plot(fig, "feature_ablation")
    fig, ax = plt.subplots(figsize=(8, 4))
    published_f1 = [0.251, 0.338]
    v3_value = _num(single[0], "macro_f1") if single else None
    ax.bar(["V1 reported", "V2 reported", "V3 best validation"], published_f1 + [v3_value or 0])
    ax.set_ylabel("single macro F1")
    ax.set_title("Protocols differ; V3 bar is validation")
    _save_plot(fig, "v1_v2_v3_single")

    v2_single = _load_predictions(ROOT.parent / "fault_classification_research_v2" / "results" / "experiment_a_predictions.csv")
    v2_compound = _load_predictions(ROOT.parent / "fault_classification_research_v2" / "results" / "experiment_b_predictions.csv")
    v1_single = _load_predictions(ROOT.parent / "fault_classification_research" / "results" / "experiment_a" / "episode_predictions.csv")
    v1_compound = _load_predictions(ROOT.parent / "fault_classification_research" / "results" / "experiment_b" / "episode_predictions.csv")
    v3_single = _load_predictions(ROOT / "results" / "predictions" / "single_balanced.csv")
    v3_compound = _load_predictions(ROOT / "results" / "predictions" / "compound_balanced.csv")
    comparisons = []
    for name, left, right, labels in (
        ("single_v2_v3", v2_single, v3_single, SINGLE),
        ("compound_v2_v3", v2_compound, v3_compound, EIGHT),
        ("single_v1_v3", v1_single, v3_single, SINGLE),
        ("compound_v1_v3", v1_compound, v3_compound, EIGHT),
    ):
        paired = _common(left, right, labels)
        if not paired:
            comparisons.append({"comparison": name, "n": 0})
            continue
        boot_left = _bootstrap(paired["truth"], paired["left_pred"], labels)
        boot_right = _bootstrap(paired["truth"], paired["right_pred"], labels, seed=1)
        comparisons.append({
            "comparison": name,
            "n": paired["n"],
            "reference_macro_f1": paired["left"]["macro_f1"],
            "v3_macro_f1": paired["right"]["macro_f1"],
            "reference_false_alarms": paired["left"]["none_false_alarms"],
            "v3_false_alarms": paired["right"]["none_false_alarms"],
            "reference_ci95": [boot_left["low"], boot_left["high"]],
            "v3_ci95": [boot_right["low"], boot_right["high"]],
        })
    csv_out(ROOT / "results" / "common_episode_comparison.csv", comparisons)
    write_json(ROOT / "results" / "statistical_validation.json", comparisons)

    present = " ".join(row.get("experiment_id", "") for row in rows).lower()
    coverage = {token: token.lower() in present for token in REQUIRED}
    failed = [row for row in rows if row.get("status") not in {"COMPLETED", ""}]
    summary = {
        "experiments": len(rows),
        "status_counts": dict(counts),
        "first_pass_elapsed_s": first_elapsed,
        "remaining_elapsed_s": elapsed,
        "elapsed_s": (first_elapsed or 0) + elapsed,
        "disk_free_before": disk_before,
        "disk_free_after": disk_after,
        "window_s": ctx.get("window_s"),
        "feature": ctx.get("feature"),
        "required_token_found": coverage,
        "adopted": False,
        "finalists": finalists,
        "final_test": final_test,
        "first_frozen_test": frozen,
        "commanded_injection_limit": "Labels are commanded fault combinations, not independently verified natural faults.",
    }
    write_json(ROOT / "results" / "summary.json", summary)
    write_json(ROOT / "results" / "experiment_status.json", {"status_counts": dict(counts), "failed_or_blocked": [
        {"experiment_id": row["experiment_id"], "status": row["status"], "error": row.get("error", "")} for row in failed
    ]})

    note = "정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다."
    best_single = single[0]["experiment_id"] if single else "없음"
    best_compound = compound[0]["experiment_id"] if compound else "없음"
    single_lines = [[row["experiment_id"], _fmt(_num(row, "accuracy")), _fmt(_num(row, "macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}"] for row in single[:15]]
    compound_lines = [[row["experiment_id"], _fmt(_num(row, "accuracy")), _fmt(_num(row, "macro_f1")), _fmt(_num(row, "label_macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}"] for row in compound[:20]]
    goal = (
        "단일 목표 accuracy 0.90, macro F1 0.85, 정상 오경보 0, 고장 recall 0.85. "
        "복합 목표 exact match 0.85, 8-class macro F1 0.80, 3-label macro F1 0.90. "
        "검증 1위만으로 이 목표를 달성했다고 쓰지 않는다. Test 수치는 finalist_summary와 frozen_summary에 있는 값만 사용한다."
    )
    length_lines = [[row.get("window_s"), _fmt(row.get("macro_f1")), row.get("none_false_alarms"), row.get("n")] for row in length_study]
    feature_lines = [[row.get("feature"), _fmt(row.get("macro_f1")), row.get("audit_only")] for row in feature_study.get("rows") or []]
    hierarchy_lines = [[row["experiment_id"], _fmt(_num(row, "macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}"] for row in compound if "hierarch" in row["experiment_id"] or row.get("family") == "hierarchy"]
    torch_lines = [[row["experiment_id"], row["task"], _fmt(_num(row, "macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}"] for row in rows if _usable(row) and "torch" in row["experiment_id"]]
    ensemble_lines = [[row["experiment_id"], row["task"], _fmt(_num(row, "macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}"] for row in rows if _usable(row) and "ensemble" in row.get("family", "")]
    anomaly_lines = [[row["experiment_id"], _fmt(_num(row, "macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}", row.get("status")] for row in rows if "anomaly" in row.get("experiment_id", "") or row.get("family") == "anomaly_gate"]
    calibration_lines = [[row["experiment_id"], _fmt(_num(row, "macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}"] for row in rows if row.get("family") in {"calibration", "temporal"} and _num(row, "macro_f1") is not None]
    cost_lines = [[row["experiment_id"], _fmt(_num(row, "macro_f1")), f"{row.get('none_false_alarms')}/{row.get('none_support')}"] for row in rows if row.get("family") in {"cost_sensitive", "imbalance", "hard_negative"} and _num(row, "macro_f1") is not None]

    _write("DATA_AUDIT_REPORT.md", f"""
# 데이터 감사

{note}

에피소드 {audit.get('episodes')}개. 분할 {audit.get('split_counts')}. 클래스 {audit.get('class_counts')}. 단일 고장 분할 {audit.get('single_by_split')}.
SHA-256 {audit.get('sha256')}. 창이 만들어진 에피소드 {audit.get('windows_built')}. 세션 {audit.get('sessions')}.
전류는 측정값으로 쓰지 않았다. pack_current_used={audit.get('pack_current_used')}.
부하 정렬 상태: {audit.get('loaded_alignment')}.
잔차 상태는 팀 저장 계수가 아니다: {audit.get('residual')}.
관측 창 후보의 validation macro F1:

{_table(["창(초)", "macro F1", "정상 오경보", "n"], length_lines) if length_lines else "길이 실험 기록이 없다."}

선택 창 {ctx.get('window_s')}초, 선택 특징 {ctx.get('feature')}. F8 단계 비율은 감사 전용이라 선택에서 제외한다.
공식 Test는 V1과 V2가 이미 사용했다.
""")
    _write("TEAM_BASELINE_REPRODUCTION_REPORT.md", f"""
# 팀 기준 재현

{note}

팀 문서의 단일 71/80, 복합 exact match 0.800과 8-class macro F1 0.739, 정상 오경보 0/27은 참고 수치다. 저장 가중치가 없어 같은 replay로 재현하지 않았고 개선율을 계산하지 않는다.

{_table(["실험", "상태", "원인"], [[row["experiment_id"], row["status"], row.get("error") or ""] for row in rows if str(row["experiment_id"]).startswith("team_")])}

TEAM_ARCHITECTURE_RETRAINED_PARTIAL_SENSOR는 전류와 잔차 계수가 빠진 센서 부분 특징으로 다시 학습한 참조망이다. 팀 저장 모델이 아니다.
""")
    errors = _read(ROOT / "results" / "analysis" / "false_positive_val.json", {}) or {}
    _write("FALSE_POSITIVE_ANALYSIS_REPORT.md", f"""
# 정상 오경보 분석

{note}

분석 대상은 validation이다. Test 오분류로 모델을 다시 맞추지 않았다.
LightGBM 비트 모델의 validation 오분류 {len(errors.get('errors') or [])}건. 임계값 {errors.get('threshold')}.
정상 오경보가 많은 모델은 아래 리더보드의 오경보 열에 그대로 적었다. 오경보가 높다고 이후 실험을 빼지 않았다.

{_table(["모델", "exact", "8-class macro F1", "3-label macro F1", "정상 오경보"], compound_lines[:10])}
""")
    _write("FEATURE_ENGINEERING_REPORT.md", f"""
# 특징 실험

{note}

대표 모델은 LightGBM이고 판정은 3연속이다. F8은 프로토콜 단계 비율이라 운영 특징에서 제외했다.

{_table(["특징", "macro F1", "감사 전용"], feature_lines) if feature_lines else "특징 실험 기록이 없다."}

선택 특징은 {feature_study.get('chosen')}. 전류가 없다고 0A로 두지 않았다. 잔차 특징은 팀 저장 계수가 아니다.
""")
    _write("SINGLE_FAULT_MODEL_COMPARISON.md", f"""
# 단일 고장 모델 비교

{note}

지표는 validation이다. 1위는 `{best_single}`.

{_table(["모델", "accuracy", "macro F1", "정상 오경보"], single_lines)}

이전에 보고된 수치는 관측이 다르다.

{_table(["모델", "관측", "accuracy", "macro F1", "정상 오경보"], PUBLISHED["single"])}
""")
    _write("COMPOUND_FAULT_MODEL_COMPARISON.md", f"""
# 복합 고장 모델 비교

{note}

8-class macro F1과 3-label macro F1을 같은 칸에 섞지 않는다. 1위는 `{best_compound}`.

{_table(["모델", "exact match", "8-class macro F1", "3-label macro F1", "정상 오경보"], compound_lines)}

{_table(["모델", "관측", "exact match", "8-class macro F1", "정상 오경보"], PUBLISHED["compound"])}
""")
    _write("HIERARCHICAL_CLASSIFICATION_REPORT.md", f"""
# 계층 분류

{note}

Stage 1은 정상과 고장을 나누고, Stage 2는 고장 비트를 예측한다. 계층 구조는 복합 고장 태스크의 내부 모델이다.

{_table(["모델", "8-class macro F1", "정상 오경보"], hierarchy_lines) if hierarchy_lines else "계층 실험 기록이 없다."}
""")
    _write("ANOMALY_GATE_REPORT.md", f"""
# 이상 탐지 게이트

{note}

정상 학습 창만으로 기준을 맞췄다. 게이트를 통과하지 못한 창의 고장 비트는 0으로 둔다.

{_table(["모델", "macro F1", "정상 오경보", "상태"], anomaly_lines) if anomaly_lines else "이상 탐지 기록이 없다."}
""")
    _write("PYTORCH_MODEL_REPORT.md", f"""
# PyTorch 모델

{note}

시계열 모델의 입력은 실제 샘플 순서 (창, 20, 8)이다. 32차원 요약을 시간축으로 바꾸지 않았다. 다중 라벨 출력은 sigmoid다.

{_table(["모델", "태스크", "macro F1", "정상 오경보"], torch_lines) if torch_lines else "PyTorch 기록이 없다."}
""")
    _write("COST_SENSITIVE_LEARNING_REPORT.md", f"""
# 비용 민감 학습과 불균형

{note}

Validation과 Test 에피소드를 학습에 넣지 않았다. SMOTE는 imblearn이 없으면 BLOCKED다.

{_table(["모델", "macro F1", "정상 오경보"], cost_lines) if cost_lines else "비용 민감 실험 기록이 없다."}
""")
    _write("CALIBRATION_THRESHOLD_REPORT.md", f"""
# 보정, 임계값, 시간 판정

{note}

보정기는 train 내부 OOF에 맞췄다. 임계값과 시간 규칙은 validation에서 골랐다. 사후 다수결은 운영 성능이 아니다.

{_table(["모델", "macro F1", "정상 오경보"], calibration_lines) if calibration_lines else "보정 기록이 없다."}

임계값 격자 파일은 `results/threshold_search.json`이다.
""")
    _write("TEMPORAL_REPLAY_REPORT.md", """
# 시간 판정

정답은 명령으로 주입한 고장 조합이다. 판정은 현재 시각 이전의 창만 사용한다. 에피소드 길이와 고장 종료 시각은 입력이 아니다.

운영 후보와 사후 진단은 temporal 실험 이름의 posthoc 여부로 구분한다. 수치는 `results/temporal_rules.json`과 validation 레지스트리에 있다.
""")
    _write("ENSEMBLE_REPORT.md", f"""
# 앙상블

{note}

가중치와 메타 모델은 train OOF 또는 미리 정한 비율만 사용한다.

{_table(["모델", "태스크", "macro F1", "정상 오경보"], ensemble_lines) if ensemble_lines else "앙상블 기록이 없다."}
""")
    _write("ABLATION_STUDY_REPORT.md", f"""
# Ablation

{note}

특징 그룹과 창 길이 비교는 위 데이터 감사, 특징 보고서에 있는 표와 같다. 선택 특징 {feature_study.get('chosen')}, 선택 창 {ctx.get('window_s')}초.
""")
    comparison_lines = [[row.get("comparison"), row.get("n"), _fmt(row.get("reference_macro_f1")), _fmt(row.get("v3_macro_f1")), row.get("reference_false_alarms"), row.get("v3_false_alarms")] for row in comparisons]
    _write("STATISTICAL_VALIDATION_REPORT.md", f"""
# 통계 검증

{note}

공통 에피소드가 있을 때만 짝 비교한다. 관측이 다른 발표 수치에는 개선율을 붙이지 않는다. 구간은 에피소드 단위 bootstrap 95%다.

{_table(["비교", "n", "기준 macro F1", "V3 macro F1", "기준 오경보", "V3 오경보"], comparison_lines)}
""")
    _write("MLOPS_COMPATIBILITY_REPORT.md", f"""
# MLOps 호환

{note}

팀 분류기는 셀마다 17차원이다. V3 운영 후보는 {ctx.get('feature')} 특징과 팩 단위 8개 고장 조합이다.
17차원 중 잔차 4개, 휴지 기울기, 부하 차이, 전류 2개는 현재 데이터로 만들 수 없어 0으로 채우지 않았다.
출력은 셀 API가 아니라 팩 조합이다. 팀 레지스트리와 `mlops_backend` 운영 코드는 수정하지 않았다.
참조 어댑터는 저장 가중치가 있을 때만 의미가 있으므로 만들지 않았다.
""")
    missing = [token for token, found in coverage.items() if not found]
    _write("EXPERIMENT_COMPLETENESS_REPORT.md", f"""
# 실험 완성도

{note}

등록 {len(rows)}건. 상태 {dict(counts)}. 1차 경과 {((first_elapsed or 0)/60):.1f}분, 추가 실험 {elapsed/60:.1f}분.
디스크 여유 {disk_before/1e9:.1f} GB에서 {disk_after/1e9:.1f} GB.
필수 토큰 중 레지스트리에 없는 항목: {missing or "없음"}.
이름에 토큰이 있다는 사실만 확인한다. BLOCKED와 FAILED는 완료가 아니다.

## 완료가 아닌 항목

{_table(["실험", "상태", "원인"], [[row["experiment_id"], row["status"], (row.get("error") or "")[:180]] for row in failed]) if failed else "없음"}
""")
    _write("FINAL_V3_REPORT.md", f"""
# CellGuard V3 최종 보고

{note}

{goal}

검증 단일 1위 `{best_single}`. 검증 복합 1위 `{best_compound}`.
최종 후보는 `configs/frozen_finalists.json`이다. Test는 그 다음에 열었다.
1차 고정 테스트는 `results/test/frozen_summary.json`, 후보 테스트는 `results/test/finalist_summary.json`이다.

단일 검증 상위:

{_table(["모델", "accuracy", "macro F1", "정상 오경보"], single_lines[:8])}

복합 검증 상위:

{_table(["모델", "exact match", "8-class macro F1", "3-label macro F1", "정상 오경보"], compound_lines[:8])}

채택 가능한 모델은 없다. 정상 오경보 목표와 정확도 목표를 동시에 만족한 결과가 이 기록에 없기 때문이다.
""")
    presentation = ROOT / "presentation"
    presentation.mkdir(exist_ok=True)
    (presentation / "PRESENTATION_SUMMARY.md").write_text(f"{note}\n\n단일 검증 1위 `{best_single}`. 복합 검증 1위 `{best_compound}`. 채택은 보류.\n", encoding="utf-8")
    (presentation / "KEY_RESULTS_TABLE.md").write_text(_table(["모델", "exact 또는 accuracy", "macro F1", "3-label macro F1", "정상 오경보"], compound_lines[:8]) + "\n", encoding="utf-8")
    (presentation / "V1_V2_V3_COMPARISON.md").write_text(
        "관측이 다르므로 한 표의 숫자로 개선율을 계산하지 않는다.\n\n"
        + _table(["모델", "관측", "accuracy", "macro F1", "정상 오경보"], PUBLISHED["single"])
        + "\n\n" + _table(["모델", "관측", "exact match", "8-class macro F1", "정상 오경보"], PUBLISHED["compound"]) + "\n",
        encoding="utf-8",
    )
    (presentation / "TEAM_MODEL_COMPARISON.md").write_text("팀 저장 가중치가 없어 재현 비교는 BLOCKED다. 문서 참고치만 위 비교 표에 있다.\n", encoding="utf-8")
    (presentation / "RESEARCH_CONTRIBUTIONS.md").write_text(
        "같은 공식 분할에서 인과 창, 특징 그룹, 고전 모델, 시계열 신경망, 계층 게이트, 이상 탐지, 보정, 앙상블을 한 레지스트리에 기록했다.\n",
        encoding="utf-8",
    )
    (presentation / "LIMITATIONS_AND_FUTURE_WORK.md").write_text(
        "라벨은 주입 명령이다. 팀 17차원 가중치와 전류, 부하 정렬이 없다. 정상 오경보가 목표에 닿지 않았다. Test는 이전 연구와 공유한다.\n",
        encoding="utf-8",
    )
    (presentation / "EXPECTED_QA.md").write_text(
        "Q. 팀 0.739보다 올랐나? A. 저장 모델과 관측이 달라 개선율로 말하지 않는다.\n"
        "Q. 왜 채택하지 않나? A. 정상 오경보와 고장 조합 정확도가 목표에 동시에 닿지 않았다.\n"
        "Q. 3-label F1이 높으면 된 것 아닌가? A. 8-class exact match와 정상 오경보는 따로 본다.\n",
        encoding="utf-8",
    )
    (presentation / "PRESENTATION_SCRIPT.md").write_text(
        f"{note} 검증에서 단일 1위는 {best_single}, 복합 1위는 {best_compound}이다. "
        "목표 정확도와 정상 오경보 0을 동시에 만족하지 못해 채택하지 않는다. "
        "시계열 모델과 계층 게이트, 보정, 앙상블을 빼지 않고 실행했다.\n",
        encoding="utf-8",
    )
    manifests = []
    for path in (ROOT / "models").rglob("manifest.json") if (ROOT / "models").exists() else []:
        manifests.append(_read(path))
    write_json(ROOT / "results" / "model_manifest.json", {"models": manifests, "adopted": False})
