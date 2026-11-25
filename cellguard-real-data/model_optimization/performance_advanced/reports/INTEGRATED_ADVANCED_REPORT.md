# 통합 비교

| 대상 | 기존 | 이번 결과 | 지표 | 판단 |
|---|---|---|---|---|
| ② 잔차 | ridge, 검증 MAE 0.003659 V | ridge가 다시 가장 낮음 | 검증 MAE, 단순 EWMA 탐지 | 개선 없음 |
| ③ 분류 | hgb_logistic_average, 내부 Macro F1 0.846 | 새 MLP 최고 0.706, 오경보 0.127 | 내부 홀드아웃 | 개선 없음. 원본 MLP 가중치 없음 |
| ⑤ RUL 셀 | GPR 650.1 | extra_trees 591.5 | MAE | 58.6사이클 감소 |
| ⑤ RUL 배치 | GPR 1022.1 | extra_trees 701.8 | MAE | 320.3사이클 감소 |
| ⑤ 포함률 | GPR 0.949 | extra_trees 0.935 | 95% 구간 | 유지되지 않음 |

RUL만 오차가 줄었다. 포함률 94.9%는 유지되지 않았다. 분류와 잔차 탐지는 기존 모델을 유지한다.

## 저장장치

물리 디스크 HealthStatus는 Healthy, OperationalStatus는 OK였다. 파일시스템 전체 검사는 복구 명령이라 실행하지 않았다. D: 여유는 약 86.8%였다. `raw.rar`는 열지 않았고 cycles.csv는 읽기만 했다.

GitHub push는 하지 않았다.
