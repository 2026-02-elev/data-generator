# RUL V2

재사용한 파일은 cycles.csv이다. 셀 113개, 관측 EOL 표본 1114행이다. `raw.rar`는 열지 않았다. 로딩 최대 메모리 137598152바이트. D: 여유 비율 0.867.

특징 후보는 내부 3겹에서만 골랐다. 같은 V1 Extra Trees 설정에서 base 내부 MAE는 base_plus_all 468.7, base_plus_slopes 513.6, base 558.3이다. 내부에서 고른 특징은 `base_plus_all`이다.

하이퍼파라미터 12개도 그 특징 위에서 내부 3겹으로만 비교했다. 내부 최저는 `downweight_censored`이다. 외부 5겹과 배치 평가는 선택에 쓰지 않았다.

이전 보고서의 셀 MAE 591.5는 보정용 셀 20%를 뺀 모델의 점수다. 이번 실행에서 같은 V1 설정을 학습 셀 전체에 맞추면 셀 MAE 545.0, 배치 MAE 701.8이다. 배치 MAE는 이전 701.7949962525065와 같다. 셀 숫자 591.5와 545.0는 같은 프로토콜이 아니다.

| 모델 | 셀 MAE | 배치 MAE | 조기 EOL |
|---|---:|---:|---:|
| extra_trees_v1_base | 545.0 | 701.8 | 0.028 |
| extra_trees_downweight_censored | 448.1 | 649.3 | 0.028 |
| random_forest | 494.5 | 711.8 | 0.037 |
| lightgbm | 536.9 | 810.1 | 0.022 |
| xgboost | 535.7 | 729.3 | 0.024 |
| catboost | 712.0 | - | 0.015 |
| torch_mlp | 2223.4 | - | 0.967 |
| torch_residual | 1734.4 | - | 0.520 |
| torch_gru | 1632.9 | - | 0.833 |
| torch_lstm | 1674.5 | - | 0.854 |
| torch_tcn | 1886.4 | - | 0.419 |
| weibull_aft | 912.1 | - | 0.076 |

내부에서 고른 후보는 `extra_trees_downweight_censored`이다. 외부 셀 MAE 448.1, 배치 MAE 649.3, 조기 EOL 0.028.

같은 프로토콜의 V1 대비 셀 MAE 차이는 97.0사이클, 배치 MAE 차이는 52.5사이클이다. 조기 EOL은 둘 다 0.028이다.

미리 정한 채택 규칙을 통과했다. 권장 모델은 `extra_trees_downweight_censored`이다.

도전 목표 550 / 650 / 포함률 0.949 / 조기 EOL 0.024 가운데 조기 EOL 0.024는 이전 보고서 숫자다. 이번 짝 비교의 조기 EOL은 0.0278이라 그 목표 숫자보다 높다. 채택 규칙의 상한은 0.034였다.

전체 데이터로 다시 맞춘 파일은 `models/rul/extra_trees_full_data.joblib`이다. 위 MAE는 그 파일의 점수가 아니라 외부 교차검증 점수다. Ren 사이클 수명이지 CellGuard 리그 수명이 아니다.
