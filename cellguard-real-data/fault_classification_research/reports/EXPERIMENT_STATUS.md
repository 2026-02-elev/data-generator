# 실험 상태

관측은 `causal_prefix20`이다. 주입이 끝날 때까지 본 모델은 감사 폴더에만 있고 최종 채택이 아니다. 정답은 명령 주입이다.

| 모델 | 상태 | 채택 |
|---|---|---|
| 팀 softmax / 멀티라벨 저장 가중치 | BLOCKED | 아니오 |
| edge replay 전체 시스템 | BLOCKED | 아니오 |
| 이전 44차원 HGB+Logistic 저장 가중치 | INCOMPATIBLE | 아니오 |
| Logistic, Linear SVM, RBF SVM, RF, Extra Trees, HGB, GB, Bagging, sklearn MLP, XGBoost, LightGBM, CatBoost | COMPLETED | A는 Logistic |
| HGB+Logistic 평균, 시간순 OOF 스택 | COMPLETED | 아니오 |
| PyTorch MLP, Deep, Residual, LayerNorm, attention, focal, CNN, TCN, GRU, LSTM | COMPLETED | 아니오 |
| 멀티라벨 동일 트리와 Classifier Chain, 멀티라벨 PyTorch | COMPLETED | B는 XGBoost, 임계값 0.4/0.6/0.7 |
| Asymmetric loss | SKIPPED_WITH_REASON | focal만 학습 |
| Platt / isotonic | SKIPPED_WITH_REASON | validation을 임계값에 이미 사용 |
| 무제한 grid, 여러 seed 반복 | SKIPPED_WITH_REASON | 기본 설정 후 유망 모델이 없어 추가 탐색을 열지 않음 |

실행 명령은 README의 `run_experiments.py --data <zip>`이다. 모델은 한 프로세스에서 순서로 학습했다. 병렬 대형 학습은 하지 않았다.

최종 채택은 실험 A Logistic, 실험 B 멀티라벨 XGBoost다. Test 지표가 더 좋은 다른 모델이 있어도 바꾸지 않았다.
