# 비용 민감 학습과 불균형

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

Validation과 Test 에피소드를 학습에 넣지 않았다. SMOTE는 imblearn이 없으면 BLOCKED다.

| 모델 | macro F1 | 정상 오경보 |
|---|---:|---:|
| compound_hard_negative_lightgbm | 0.340 | 8/19 |
| compound_random_oversample_lightgbm | 0.227 | 19/19 |
| imbalance_undersample_none | 0.189 | 19/19 |
| imbalance_inverse_combination_weight | 0.212 | 19/19 |
| imbalance_none_fp_penalty | 0.253 | 18/19 |
| imbalance_pos_weight | 0.205 | 19/19 |
| imbalance_episode_equal_weight | 0.234 | 12/19 |
| imbalance_window_cap_2 | 0.081 | 19/19 |
| imbalance_iterative_hard_negative | 0.282 | 16/19 |
| imbalance_jitter_train_only | 0.251 | 13/19 |
