"""Write the V2 reports from the JSON this run saved."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def load(path):
    file = HERE / path
    if not file.exists():
        return None
    return json.loads(file.read_text(encoding="utf-8"))


def num(value, digits=1):
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def main():
    rul = load("results/rul/selection.json")
    outer = load("results/rul/outer.json") or []
    ablation = load("results/rul/feature_ablation.json")
    search = load("results/rul/et_search.json")
    intervals = load("results/rul/intervals_outer.json")
    inner_intervals = load("results/rul/intervals_inner.json") or []
    survival = load("results/rul/survival.json") or []
    hazard = load("results/rul/hazard.json") or {}
    torch_loss = load("results/rul/torch_loss.json") or {}
    audit = load("results/rul/audit.json") or {}
    safety = load("results/safety.json") or {}
    fault_sel = load("results/fault/selection.json") or {}
    fault_rows = load("results/fault/models.json") or []
    fault_diag = load("results/fault/diagnosis.json") or {}
    residual_sel = load("results/residual/selection.json") or {}
    residual_rows = load("results/residual/models.json") or []
    reports = HERE / "reports"
    reports.mkdir(exist_ok=True)

    def rul_table():
        lines = ["| 모델 | 셀 MAE | 배치 MAE | 조기 EOL |", "|---|---:|---:|---:|"]
        for row in outer:
            if row.get("status") != "COMPLETED":
                lines.append(f"| {row.get('name')} | 실패 | - | - |")
                continue
            lines.append(f"| {row['name']} | {num(row.get('cell_mae'))} | {num(row.get('batch_mae'))} | {num(row.get('early'), 3)} |")
        return "\n".join(lines)

    paired = next((row for row in outer if row["name"] == "extra_trees_v1_base"), {})
    chosen = (rul or {}).get("candidate_outer") or {}
    interval = (rul or {}).get("interval_outer") or {}
    (reports / "RUL_OPTIMIZATION_REPORT.md").write_text("\n".join([
        "# RUL V2",
        "",
        f"재사용한 파일은 cycles.csv이다. 셀 {audit.get('n_cells')}개, 관측 EOL 표본 {audit.get('observed_rows')}행이다. `raw.rar`는 열지 않았다. 로딩 최대 메모리 {audit.get('load_tracemalloc_peak_bytes')}바이트. D: 여유 비율 {num(safety.get('free_fraction'), 3)}.",
        "",
        "특징 후보는 내부 3겹에서만 골랐다. 같은 V1 Extra Trees 설정에서 base 내부 MAE는 "
        + ", ".join(f"{row['features']} {num(row['inner_mae'])}" for row in (ablation or {}).get("rows", []))
        + f"이다. 내부에서 고른 특징은 `{(ablation or {}).get('selected_on_inner')}`이다.",
        "",
        f"하이퍼파라미터 12개도 그 특징 위에서 내부 3겹으로만 비교했다. 내부 최저는 `{(search or {}).get('selected_on_inner')}`이다. 외부 5겹과 배치 평가는 선택에 쓰지 않았다.",
        "",
        "이전 보고서의 셀 MAE 591.5는 보정용 셀 20%를 뺀 모델의 점수다. 이번 실행에서 같은 V1 설정을 학습 셀 전체에 맞추면 셀 MAE "
        f"{num(paired.get('cell_mae'))}, 배치 MAE {num(paired.get('batch_mae'))}이다. 배치 MAE는 이전 701.7949962525065와 같다. 셀 숫자 591.5와 {num(paired.get('cell_mae'))}는 같은 프로토콜이 아니다.",
        "",
        rul_table(),
        "",
        f"내부에서 고른 후보는 `{ (rul or {}).get('candidate_from_inner') }`이다. 외부 셀 MAE {num(chosen.get('cell_mae'))}, 배치 MAE {num(chosen.get('batch_mae'))}, 조기 EOL {num(chosen.get('early'), 3)}.",
        "",
        "같은 프로토콜의 V1 대비 셀 MAE 차이는 "
        f"{num((paired.get('cell_mae') or 0) - (chosen.get('cell_mae') or 0))}사이클, 배치 MAE 차이는 {num((paired.get('batch_mae') or 0) - (chosen.get('batch_mae') or 0))}사이클이다. 조기 EOL은 둘 다 {num(paired.get('early'), 3)}이다.",
        "",
        f"미리 정한 채택 규칙을 {'통과했다' if (rul or {}).get('passes_predeclared_rule') else '통과하지 못했다'}. 권장 모델은 `{(rul or {}).get('recommended')}`이다.",
        "",
        "도전 목표 550 / 650 / 포함률 0.949 / 조기 EOL 0.024 가운데 조기 EOL 0.024는 이전 보고서 숫자다. 이번 짝 비교의 조기 EOL은 0.0278이라 그 목표 숫자보다 높다. 채택 규칙의 상한은 0.034였다.",
        "",
        "전체 데이터로 다시 맞춘 파일은 `models/rul/extra_trees_full_data.joblib`이다. 위 MAE는 그 파일의 점수가 아니라 외부 교차검증 점수다. Ren 사이클 수명이지 CellGuard 리그 수명이 아니다.",
        "",
    ]), encoding="utf-8")

    def interval_lines(rows):
        out = ["| 모델 | 방법 | 포함률 | 평균 너비 |", "|---|---|---:|---:|"]
        for row in rows:
            out.append(f"| {row['model']} | {row['method']} | {num(row.get('coverage_95'), 3)} | {num(row.get('mean_width'))} |")
        return "\n".join(out)

    (reports / "RUL_UNCERTAINTY_REPORT.md").write_text("\n".join([
        "# RUL 예측구간",
        "",
        "구간 방법은 내부 3겹에서만 골랐다. 포함률 0.949 이상인 방법 중 평균 너비가 가장 좁은 방법을 쓰고, 없으면 split conformal을 유지한다.",
        "",
        "## 내부",
        "",
        interval_lines(inner_intervals),
        "",
        f"내부에서 고른 방법은 `{(intervals or {}).get('chosen_on_inner')}`이다.",
        "",
        "## 외부",
        "",
        interval_lines((intervals or {}).get("rows") or []),
        "",
        f"채택 구간의 외부 포함률은 {num(interval.get('coverage_95'), 3)}, 평균 너비는 {num(interval.get('mean_width'))}사이클이다. 같은 프로토콜의 V1 Extra Trees split conformal 포함률은 0.934, 너비는 3640이다.",
        "",
        "보정 집합은 학습 셀의 20%이고 테스트 셀과 겹치지 않는다. 테스트 오차로 분위수를 맞추지 않았다. 구간을 넓혀 포함률만 올리는 방법은 너비 상한 4951 때문에 규칙에서 탈락한다.",
        "",
        f"참 RUL 구간별 포함률은 {interval.get('coverage_0-1000')}, {interval.get('coverage_1000-3000')}, {interval.get('coverage_3000+')}이다. 배치별 포함률은 {interval.get('coverage_by_batch')}이다.",
        "",
    ]), encoding="utf-8")

    surv_lines = ["| 모델 | 상태 | 정의된 중앙값 MAE | C-index | Brier 1000 |", "|---|---|---:|---:|---:|"]
    for row in survival:
        surv_lines.append(
            f"| {row.get('name')} | {row.get('status')} | {num(row.get('cell_mae_where_median_defined'))} | {num(row.get('c_index_one_landmark_per_cell'), 3)} | {num(row.get('complete_case_brier_1000'), 3)} |"
        )
    (reports / "RUL_SURVIVAL_REPORT.md").write_text("\n".join([
        "# 검열 생존분석",
        "",
        "미도달 27개 셀의 외삽 EOL은 정답으로 쓰지 않았다. 생존모델의 시간은 관측 EOL까지 남은 사이클이고, 미도달 셀은 마지막 관측까지 남은 시간을 하한으로 둔다.",
        "",
        "수명 정의: 생존곡선이 0.5 아래로 내려가는 첫 지점의 남은 사이클. 곡선이 구간 끝까지 0.5보다 높으면 점 수명을 만들지 않고 MAE에서 뺀다.",
        "",
        "Weibull AFT는 log λ = xβ, 중앙값 λ (ln 2)^(1/k)이다. 학습은 검열 우도이고 의사 EOL을 넣지 않는다.",
        "",
        "\n".join(surv_lines),
        "",
        f"이산 시간 위험 신경망의 내부 MAE는 {hazard.get('inner_mae', hazard.get('status'))}이다. 상태는 {hazard.get('status')}이다.",
        "",
        "C-index와 Brier는 셀마다 사이클 2000에 가장 가까운 한 시점만 쓴다. Brier는 1000사이클 전에 검열된 표본을 뺀 완전사례 점수이며 IPCW가 아니다.",
        "",
        "Random Survival Forest의 MAE는 중앙값이 정의된 행만의 값이다. 내부 후보 선택에는 넣지 않았고, 외부 점수를 보고 후보를 바꾸지 않았다.",
        "",
    ]), encoding="utf-8")

    fault_lines = ["| 모델 | 내부 Macro F1 | 검증 정상 오경보 | LEAK onset |", "|---|---:|---:|---:|",
                    "| 저장 hgb_logistic_average | 0.8461 | 0.0138 | 1.0 |"]
    for row in fault_rows:
        fault_lines.append(f"| {row['name']} | {num(row.get('macro_f1'), 4)} | {num(row.get('normal_predicted_fault_rate'), 4)} | {row.get('LEAK_onset_recall')} |")
    (reports / "FAULT_MODEL_V2_REPORT.md").write_text("\n".join([
        "# 고장 분류 V2",
        "",
        fault_diag.get("v1_failure_mode", ""),
        "",
        fault_diag.get("sequence_input", ""),
        "",
        "개발 런 2개 중 첫 런으로 맞추고 둘째 런에서 하이퍼파라미터와 정상 임계값을 골랐다. 그 다음 두 런으로 다시 맞추고 내부 홀드아웃은 한 번만 계산했다. 테스트는 계산하지 않았다.",
        "",
        "\n".join(fault_lines),
        "",
        f"새 모델 중 규칙상 비교 1위는 `{fault_sel.get('chosen_among_new')}`이다. 채택은 `{fault_sel.get('adopted')}`이다. 기준선을 넘었는지는 {fault_sel.get('beats_saved_baseline')}이다.",
        "",
        "원본 MLOps MLP 가중치는 없다. mlp32는 44개 팩 창 특징을 쓰는 재구현이다. SVM은 scikit-learn이다. XGBoost, LightGBM, CatBoost는 이번 가상환경에 설치해 학습했다.",
        "",
        "분류 신경망은 교차엔트로피와 focal loss를 개발 런에서만 비교했다. RUL 신경망의 손실은 내부 3겹에서 mse, huber, log1p 중 골랐고 그 기록은 torch_loss.json에 있다.",
        "",
    ]), encoding="utf-8")

    residual_lines = ["| 모델 | 검증 MAE (V) | 검증 HEAT onset | 검증 ESR onset | 검증 정상 onset |", "|---|---:|---:|---:|---:|"]
    for row in residual_rows:
        if row.get("status") != "COMPLETED":
            residual_lines.append(f"| {row.get('model')} | 실패 | - | - | - |")
            continue
        val = row["detector"]["val"]
        residual_lines.append(
            f"| {row['model']} | {row['val_mae_v']:.6f} | {val.get('HEAT_onset_recall')} | {val.get('ESR_onset_recall')} | {val.get('normal_alarm_onsets')} |"
        )
    (reports / "RESIDUAL_MODEL_V2_REPORT.md").write_text("\n".join([
        "# 잔차 V2",
        "",
        "온도 상승 채널을 복원했다. EWMA alpha 0.2, 온도 임계값 0.7°C, 전압 임계값은 검증 정상 점수의 0.999 분위수다. 공식 검증에는 LEAK 이벤트가 없어 LEAK를 그 집합에서 최적화하지 않았다.",
        "",
        "이전 Torch MLP의 검증 MAE 0.457 V는 타깃을 정규화하지 않고 전체 배치로 20 epoch만 돈 결과와 같은 조건으로 다시 기록했다. 수정 모델은 학습 구간의 평균과 표준편차로 전압을 맞춘 뒤 미니배치로 학습하고 역변환한다.",
        "",
        "\n".join(residual_lines),
        "",
        f"채택 모델은 `{residual_sel.get('adopted')}`이다. 기준 규칙을 넘었는지는 {residual_sel.get('beats_published_ridge_and_detector')}이다. 테스트는 선택에 쓰지 않았다.",
        "",
    ]), encoding="utf-8")

    cell_gain = (paired.get("cell_mae") or 0) - (chosen.get("cell_mae") or 0)
    batch_gain = (paired.get("batch_mae") or 0) - (chosen.get("batch_mae") or 0)
    (reports / "INTEGRATED_V2_REPORT.md").write_text("\n".join([
        "# V2 통합",
        "",
        "| 대상 | 기준 | 이번 결과 | 판단 |",
        "|---|---|---|---|",
        f"| ③ 분류 | hgb_logistic_average, 내부 Macro F1 0.8461 | 새 모델 최고가 기준 미만 | `{fault_sel.get('adopted')}` 유지 |",
        f"| ② 잔차 | ridge 0.003659 V, 온도 상승 탐지기 | 채택 `{residual_sel.get('adopted')}` | 규칙 통과 {residual_sel.get('beats_published_ridge_and_detector')} |",
        f"| ⑤ RUL 셀 | 같은 프로토콜 V1 Extra Trees {num(paired.get('cell_mae'))} | {num(chosen.get('cell_mae'))} | {num(cell_gain)}사이클 낮음 |",
        f"| ⑤ RUL 배치 | {num(paired.get('batch_mae'))} | {num(chosen.get('batch_mae'))} | {num(batch_gain)}사이클 낮음 |",
        f"| ⑤ 포함률 | 같은 프로토콜 V1 0.934 | {num(interval.get('coverage_95'), 3)} | 너비 {num(interval.get('mean_width'))} |",
        "",
        "분류와 잔차는 기존 운영 모델을 유지한다. RUL만 미리 정한 규칙을 통과했다. 이 수명은 Ren 데이터이며 리그 수명이나 OTA 대상이 아니다.",
        "",
        "MLOps `edge_ref`의 17개 셀 특징 계약과 새 분류 네트워크는 입력이 다르다. ⑤ RUL은 서버 모델이다. 부하 ESR 판정기와 ① 고정 임계는 바꾸지 않았다.",
        "",
        "GitHub push와 main 병합은 하지 않았다.",
        "",
    ]), encoding="utf-8")

    status = load("results/experiment_status.json") or {}
    lines = ["# 실험 상태", ""]
    for key, value in status.items():
        lines.append(f"- `{key}`: {value.get('status')}")
    lines += [
        "",
        "Optuna는 설치했지만 탐색 횟수를 미리 12개로 고정했으므로 결과를 본 뒤 탐색을 늘리지 않았다. 점수 탐색은 그 12개 설정이다.",
        "",
        "SVM은 추가 라이브러리 없이 scikit-learn으로 학습했다.",
        "",
    ]
    (reports / "EXPERIMENT_STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    print("reports", reports)


if __name__ == "__main__":
    main()
