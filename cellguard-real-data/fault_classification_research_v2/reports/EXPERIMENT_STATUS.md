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
| 고장 시작 이후 5–60초 진단 | COMPLETED. validation만. 운영 점수 아님 |
| 프로토콜 단독·결합 감사 | COMPLETED. validation만. 운영 후보 아님 |
| 부분 17차원, train 잔차, 확장 특징 | COMPLETED. 32차원 센서를 넘지 못함 |
| 멀티라벨 LightGBM, 임계값·Platt·isotonic | COMPLETED. test 1회. macro F1 0.425, 오경보 19/26 |
| 연속 2회, 5창 중 3회, EWMA, hysteresis, 60초 억제 | COMPLETED. validation만 |
| 에피소드 bootstrap | COMPLETED. 이미 연 test 예측만 사용 |
| 셀 집계 max, mean, noisy-OR | COMPLETED. validation macro F1 0.029. Test 없음 |
| CatBoost, TCN, GRU, LSTM, 분기망, 앙상블 | SKIPPED_WITH_REASON. 오경보 조건을 만족하는 단일 모델이 없음 |
| 최종 채택 | 보류 |

정답은 명령 주입이다.
