# 실험 감사

감사 기준은 커밋 `7d5317f`이다. V1 커밋 `18baaee`와 V2 결과 파일은 읽기만 했다. 이 감사는 모델을 다시 탐색하지 않는다.

## 채택 모델

| 역할 | 채택 | 근거 파일 |
|---|---|---|
| ② 정상 전압 | Ridge, α=0.1 | `performance_advanced_v2/results/residual/selection.json`의 `adopted`는 `ridge` |
| ③ 고장 분류 | `hgb_logistic_average` | `results/fault/selection.json`의 `adopted`. 새 모델은 저장 모델을 넘지 못함 |
| ⑤ 잔여 수명 | Extra Trees, 확장 특징 14개, 미도달 표본 가중치 0.25 | `results/rul/selection.json`의 `recommended`는 `extra_trees_downweight_censored` |

전압 예측의 채택과 이상 탐지기의 채택은 다르다. 탐지기는 지속 잔차와 온도 상승 채널이다. V1의 온도 없는 EWMA는 ESR, LEAK, HEAT onset이 모두 0이었고 채택되지 않았다.

## 실행된 모델과 실행되지 않은 모델

V2 RUL 외부 평가는 Extra Trees 기준선, 가중치 0.25 Extra Trees, Random Forest, LightGBM, XGBoost, CatBoost, Torch MLP, residual, GRU, LSTM, TCN, Weibull AFT를 기록한다. 생존 모델은 RSF와 GBSA를 별도 파일에 기록한다. 내부 선택에는 Extra Trees 12개 설정, 특징 3종, Torch 손실 3종이 있다.

Optuna는 설치만 되어 있고 탐색은 미리 정한 12개 격자다. V1에서 학습하지 않은 GRU, LSTM, TCN은 V2에서 학습했다. DeepSurv라는 이름의 별도 모델은 없다. 이산 hazard 망이 그 자리에 해당하며 내부 MAE 2033.8로 채택되지 않았다.

고장 분류에서 새 booster와 Torch 망, 블렌드는 내부 홀드아웃에서 저장 모델을 넘지 못했다. 테스트는 V2에서 다시 채점하지 않았다. 잔차 도전 모델도 Ridge 검증 MAE를 넘지 못했다.

## 학습, 검증, 테스트

고장 분류의 고정 분할 시드는 `20261111`이다. 학습 6개 run, 공식 검증 5개 run, 테스트 3개 run이다. 공식 검증에는 LEAK 행이 없다. LEAK 선택은 학습 run 안의 마지막 LEAK run 1개를 내부 홀드아웃으로 쓴다. 개발 적합은 그보다 앞선 학습 run만 사용한다.

RUL은 Ren `cycles.csv`의 113셀이다. 도달 86, 미도달 27이다. 특징 선택과 하이퍼파라미터, 손실, 구간 방법은 내부 시드 7의 3-fold만 사용한다. 외부 시드 0의 5-fold와 배치 홀드아웃은 확인용이다. 외부 점수로 후보를 바꾸지 않았다.

## 전처리와 저장

RUL 기본 특징 5개는 기존 `rul.features`와 같다. 확장 9개는 예측 시각까지 자른 이력만 사용한다. 스케일러는 fold의 학습 셀에서만 맞춘다. 전체 데이터 joblib은 교차검증 모델이 아니다.

분류 특징은 팩 창 44개다. 저장 파일은 `model_optimization/models/fitted/hgb_logistic_average/model.joblib`이며 HGB와 logistic을 담는다. 클래스 순서는 저장 모델 안에서 `ESR, HEAT, LEAK, NORMAL`이고, 평균 확률은 manifest 순서 `NORMAL, ESR, LEAK, HEAT`로 다시 맞춘다.

Ridge 계수는 `results/phase6/model_package/ridge_numpy.npz`에 있다. 입력 14개, 출력 4개 셀 전압이다. 목표 변수는 볼트이며 별도의 역변환은 없다.

## 보고서와 원본 수치

`final_validation/src/run_checks.py`가 V2 통합 보고서의 448.1, 649.3, 0.952를 `outer.json`과 `intervals_outer.json`의 반올림과 대조했다. 결과는 `results/checks.json`의 `all_numeric_claims_match_json: true`이다.

정확한 값은 셀 MAE 448.06098596459026, 배치 MAE 649.3284176631701, 포함률 0.952423698384201이다.
