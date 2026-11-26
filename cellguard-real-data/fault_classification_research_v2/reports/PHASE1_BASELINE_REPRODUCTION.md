# Phase 1 — 기준선 재현

상태는 **PARTIAL_REPRODUCTION**이다.

최신 `origin/main`은 `3ab8b19`이다. V1이 본 `a52040d` 이후 차이는 AI 결과 필드와 문서이고, `app/edge_ref/classifier.py`, `app/pipelines/classifier.py`, `scripts/train_faults.py`는 그대로다. 분류 계약의 기준은 두 커밋에서 같다.

저장 가중치, 잔차 계수, 부하 ESR 계수는 `origin/main`에 없다. 비공개 파일을 가져오지 않았다. 없으면 막히는 항목은 아래와 같다.

| 파일 | 역할 | 없으면 막히는 실험 |
|---|---|---|
| 분류기 `layers`, `norm_mean`, `norm_std` | softmax 또는 multilabel MLP | 저장 가중치 그대로 평가 |
| 잔차 `coef`, `residual_std_mv`, `ewma_lambda`, `threshold` | `z`와 잔차 경보 | 17차원 중 `z_*` 4개와 잔차 3연속 |
| 부하 ESR 임계값과 셀 기준 | 단발 ESR 판정 | 통합 edge replay |

팀 `window_features`는 잔차 `z`, 충전·방전 구간, 전류를 쓴다. 전류를 쓰지 않는 모델은 코드에서 전류를 NaN으로 두고, 유한한 전류가 없으면 `abs_current_a=0`, `current_valid=0`이 된다. 그것은 측정 전류가 0A라는 뜻이 아니다. 이 데이터의 팩 전류는 비어 있으므로 그 두 칸은 재현하더라도 정보가 없다.

`z_mean`, `z_std`, `z_min`, `z_max`는 잔차 계수가 있어야 한다. 계수가 없는데 0으로 채워 팀 모델과 같다고 하지 않았다. 학습 스크립트는 `normalized_sample_v1`의 `t_sim_s`와 명령 플래그를 기대하고, 이 ZIP의 telemetry는 `timestamp_utc`라 그 스크립트를 그대로 돌리면 같은 입력이 아니다. 운영 등록은 호출하지 않았다.

재현한 공통 조건은 20초 인과 윈도우의 전압·온도 특징과 17→32 MLP가 아니라 같은 입력 폭의 MLP이다. 이름은 팀 저장 모델이 아니다. 2026-11-23 문서의 80%와 macro F1 0.739는 다시 계산하지 않았다.

이어서 train baseline에서만 단일 상태 잔차를 맞췄다. 셀마다 학습 행은 16352개이고, 전류 항과 충전·방전·전환 계수는 없다. 이름은 `TRAIN_ONLY_SINGLE_REGIME`이며 팀 저장 잔차가 아니다. 이 잔차의 창 통계를 Logistic에 넣으면 validation macro F1은 0.039다. 32차원 센서 창 0.145보다 낮다. 팀 `train_faults.py`는 `t_sim_s`와 명령 플래그를 전제하므로 이 ZIP에 그대로 실행하지 않았다.

정답은 명령 주입이다. 자연 고장의 독립 검증이 아니다.
