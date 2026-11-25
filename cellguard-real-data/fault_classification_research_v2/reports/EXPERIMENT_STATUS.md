# 실험 상태

| 항목 | 상태 |
|---|---|
| 저장 가중치 edge replay | BLOCKED |
| 잔차 계수, 부하 ESR 계수 | BLOCKED |
| 팀 학습 스크립트를 이 ZIP에 직접 실행 | NOT_APPLICABLE. 스키마가 `t_sim_s`와 명령 플래그를 전제한다 |
| 20초 인과 창 Logistic, Extra Trees, HGB, LightGBM, MLP | COMPLETED |
| 창 길이 10, 20, 30, 60초 | COMPLETED. validation만 |
| 연속 1, 3, 5회 | COMPLETED. 5회는 validation만 |
| 부하 특징 | 제외. 정렬 NOT_RELIABLE, 펄스 유무가 ESR 절차와 묶임 |
| CatBoost, TCN, GRU, LSTM, 분기망, Platt | SKIPPED_WITH_REASON. 정상 오경보가 모든 정상 에피소드에서 발생해 망을 늘리지 않음 |
| 최종 채택 | 보류 |

정답은 명령 주입이다.
