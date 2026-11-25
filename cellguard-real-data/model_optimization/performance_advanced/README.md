# CellGuard 성능 고도화

고장 분류, 잔차 예측, Ren 잔여 수명을 기존 결과 위에서 다시 비교했다. 모델 크기와 지연은 이번 목표에서 빼었다. `raw.rar`는 열지 않았다.

## 데이터

고장과 잔차는 `cellguard-real-data/data/processed/cgt_eligible.csv`의 기존 세션 분할을 쓴다. RUL은 읽기 전용 `cycles.csv`만 쓴다. 113셀, 1,129,887행이며 공개 보고서와 같다. Ren 결과와 리그 결과를 한 수명 숫자로 섞지 않는다.

## 비교

| 대상 | 유지한 모델 | 이번 시도 | 결과 |
|---|---|---|---|
| 분류 | hgb_logistic_average | Deep MLP, Residual MLP, LayerNorm MLP, feature attention | 내부 홀드아웃에서 오경보와 Macro F1이 나빠 미채택 |
| 잔차 | ridge alpha 0.1 | HistGradientBoosting, Torch MLP | 검증 MAE는 ridge가 가장 낮음. 단순 EWMA 탐지율은 0 |
| RUL | 재현 GPR, 셀 MAE 650.1 | Extra Trees 외 7개 | Extra Trees 셀 MAE 591.5, 배치 MAE 701.8. 95% 포함률은 0.935로 GPR 0.949보다 낮음 |

MLOps MLP 원본 가중치는 없다. 소스 구조는 셀당 17개 특징, 17→32 ReLU→4다. 이번 분류 네트워크는 30초 팩 창 44개 특징이라 그 모델의 재현이 아니다.

## PyTorch 구조

분류 네트워크는 30초 팩 창 44개 특징이다. deep MLP는 44→64 ReLU→64 ReLU→4, residual MLP는 폭 64 잔차 블록, LayerNorm MLP는 44→64→32→4, feature attention은 특징 가중 뒤 44→32→4다. 개발 구간 두 세션에서만 25 epoch을 학습했고, 공식 검증과 테스트로 조기 종료하지 않았다. 네 모델 모두 오경보 상한 0.016을 넘겨 가중치를 저장하지 않았다.

RUL torch 모델은 특징 5개, 은닉 32, 40 epoch이다. 일반 MLP 셀 MAE는 7208.3, 잔차 MLP는 6442.9로 재현 GPR 650.1보다 나쁘다. 에폭을 결과 보고 늘리지 않았다.

잔차 torch MLP는 정상 쌍에서 20 epoch을 학습했고 검증 MAE 0.4565 V다. ridge 0.003659 V를 대체하지 않는다.

XGBoost, LightGBM, CatBoost, SVM, 분류 앙상블, 잔차 Random Forest와 Extra Trees, GRU, LSTM, TCN, Transformer, DeepSurv는 이번 실행에서 학습하지 않았다. 원본 MLOps MLP 가중치는 없다.

## 학습

한 번에 한 실험만 실행한다.

```text
python src/rul_models/run_rul.py
python src/fault_models/run_fault.py
python src/residual_models/run_residual.py
python src/evaluation/write_reports.py
```

작업 디렉터리는 `performance_advanced`이고, Python 경로에는 이 저장소의 `model_optimization/src`와 `cellguard-real-data`가 필요하다. RUL 스크립트는 MLOps 저장소의 `app/pipelines/rul.py`를 읽기 전용으로 불러 GPR을 재현한다.

## 저장된 RUL 모델

`models/rul/extra_trees.joblib`는 교차검증이 끝난 뒤 전체 Ren 셀로 다시 맞춘 파일이다. 보고서의 MAE는 이 파일이 아니라 교차검증 점수다.

```text
python scripts/predict_rul.py --soh 0.90 --soh-slope -0.02 --esr-ratio 1.1 --esr-slope 0.01 --cycle-k 2
```

## 평가

RUL은 셀 단위 5겹과 배치를 통째로 빼는 평가를 구분한다. 오차는 85% EOL에 도달한 셀만 사용한다. 미도달 셀의 외삽 수명은 테스트 정답이 아니다. 저장 점수는 `results/rul/*.json`이고, 테스트는 `python -m pytest tests -q`다.

분류는 앞 실험의 내부 홀드아웃만 보고, 넘지 못하면 테스트를 다시 보지 않는다. 잔차 테스트 탐지율은 계산했지만 선택 키가 아니다. 모든 단순 EWMA 탐지율이 0이라 순서가 바뀌지 않는다.

## MLOps와 SAD

부하 ESR 판정기와 ① 고정 임계 보호는 바꾸지 않았다. 새 분류 네트워크는 edge_ref의 17개 특징 계약과 맞지 않으며, 채택하지도 않았다. RUL은 서버 모델이고 OTA 대상이 아니다.

## 한계

팩 1개와 14개 리그 세션이다. 공식 검증에는 LEAK가 없다. Ren 포함률은 GPR보다 낮다. XGBoost, LightGBM, CatBoost, 생존분석 라이브러리는 설치하지 않았다. GitHub에는 올리지 않았다.
