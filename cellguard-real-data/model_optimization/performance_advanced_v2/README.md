# CellGuard 성능 고도화 V2

`performance_advanced`의 결과를 기준선으로 두고, 그때 빠졌던 모델과 RUL 구간을 같은 분할에서 비교했다. `raw.rar`는 열지 않았다. 분류와 잔차의 테스트 세션은 선택에 쓰지 않았다.

## 데이터

고장과 잔차는 `cgt_eligible.csv`와 기존 30초 창 캐시를 쓴다. RUL은 읽기 전용 `cycles.csv`를 한 번 읽어 200사이클 창, 250사이클 간격의 랜드마크로 줄인다. 113개 셀이 독립 개체이고, 1,129,887개 행을 독립 표본으로 쓰지 않는다.

## 비교

| 대상 | 유지 또는 채택 | 결과 |
|---|---|---|
| 분류 | `hgb_logistic_average` | XGBoost, LightGBM, CatBoost, SVM, 개선 신경망, GRU, LSTM, TCN, 가중 평균이 내부 Macro F1 0.8461과 오경보 0.016을 함께 넘지 못함 |
| 잔차 | ridge α 0.1 | 검증 MAE 0.003659 V가 다시 가장 낮음. 온도 상승 채널을 복원하면 검증 HEAT onset은 0.6 |
| RUL | Extra Trees, 검열 표본 가중치 0.25, 확장 특징 | 같은 프로토콜의 V1 대비 셀 MAE 545.0에서 448.1, 배치 MAE 701.8에서 649.3. 95% 포함률 0.952, 평균 너비 3347 |

이전 보고서의 셀 MAE 591.5는 보정 셀 20%를 빼고 맞춘 점수다. 이번 V1 재학습은 학습 셀 전체를 썼고 배치 MAE만 701.7949962525065로 같다.

## 구조

분류 신경망은 44개 집계 특징의 MLP, LayerNorm, Residual과, 같은 런의 최근 16샘플 전압·온도를 받는 GRU, LSTM, TCN이다. RUL 신경망은 랜드마크 특징의 MLP, Residual과 과거 8개 랜드마크의 GRU, LSTM, TCN이다. 손실은 내부 겹에서 mse, Huber, log1p 중 골랐다.

RUL 생존모델은 Weibull AFT, Random Survival Forest, Gradient Boosting Survival, 이산 시간 위험 신경망이다. 미도달 셀의 외삽 EOL은 정답이 아니다.

## 학습

작업 디렉터리는 `performance_advanced_v2`이다.

```text
python src/rul_v2.py
python src/fault_v2.py
python src/residual_v2.py
python src/write_reports.py
python -m pytest tests -q
```

한 번에 한 실험만 실행한다. 하이퍼파라미터와 구간 방법은 내부 검증에서만 고른다.

## 추론

`models/rul/extra_trees_full_data.joblib`는 교차검증 뒤에 전체 Ren 셀로 다시 맞춘 파일이다. 보고서 MAE는 외부 교차검증 점수다.

```text
python scripts/predict_rul.py --features 0.90,-0.02,1.1,0.01,2,0,0,0,0,0,0.1,0.01,0.3,0
```

특징 순서는 파일 안의 `features`를 따른다.

## MLOps와 SAD

⑤ RUL은 서버 모델이고 OTA로 내리지 않는다. 새 분류 네트워크는 셀당 17개 특징 계약과 맞지 않으며 채택하지 않았다. 부하 ESR 판정기와 ① 고정 임계는 그대로다.

## 한계

팩 1개와 14개 리그 세션이다. 공식 검증에는 LEAK가 없다. Ren 결과를 리그 수명으로 말하지 않는다. 조기 EOL 목표 0.024는 이전 보고서 숫자이고, 이번 짝 비교에서는 V1과 새 모델이 모두 0.0278이다. GitHub에는 올리지 않았다.
