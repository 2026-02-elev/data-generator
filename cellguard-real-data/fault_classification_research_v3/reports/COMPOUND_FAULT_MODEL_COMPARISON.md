# 복합 고장 모델 비교

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

8-class macro F1과 3-label macro F1을 같은 칸에 섞지 않는다. 1위는 `compound_hard_negative_lightgbm`.

| 모델 | exact match | 8-class macro F1 | 3-label macro F1 | 정상 오경보 |
|---|---:|---:|---:|---:|
| compound_hard_negative_lightgbm | 0.414 | 0.340 | 0.669 | 8/19 |
| anomaly_lof | 0.328 | 0.297 | 0.682 | 13/19 |
| temporal_sticky_3 | 0.319 | 0.291 | 0.682 | 13/19 |
| hierarchy_lightgbm_hard | 0.319 | 0.291 | 0.682 | 13/19 |
| compound_lightgbm_bits_seed_0 | 0.319 | 0.291 | 0.682 | 13/19 |
| compound_lightgbm_bits_seed_1 | 0.319 | 0.291 | 0.682 | 13/19 |
| compound_lightgbm_bits_seed_2 | 0.319 | 0.291 | 0.682 | 13/19 |
| compound_ensemble_lgbm_xgb | 0.353 | 0.284 | 0.551 | 7/19 |
| imbalance_iterative_hard_negative | 0.319 | 0.282 | 0.691 | 16/19 |
| anomaly_one_class_svm | 0.310 | 0.279 | 0.653 | 13/19 |
| temporal_sticky_5 | 0.457 | 0.278 | 0.540 | 3/19 |
| compound_ensemble_et_lgbm | 0.319 | 0.270 | 0.668 | 15/19 |
| calibration_platt | 0.328 | 0.260 | 0.670 | 16/19 |
| temporal_first_stable | 0.405 | 0.255 | 0.544 | 13/19 |
| imbalance_none_fp_penalty | 0.319 | 0.253 | 0.668 | 18/19 |
| imbalance_jitter_train_only | 0.310 | 0.251 | 0.620 | 13/19 |
| calibration_isotonic | 0.302 | 0.250 | 0.681 | 18/19 |
| compound_multiclass_random_forest | 0.250 | 0.248 | 0.616 | 19/19 |
| hierarchy_stage2_all_episodes | 0.310 | 0.234 | 0.624 | 12/19 |
| calibration_temperature | 0.310 | 0.234 | 0.624 | 12/19 |

| 모델 | 관측 | exact match | 8-class macro F1 | 정상 오경보 |
|---|---:|---:|---:|---:|
| 팀 문서 참고 | 참고 | 0.800 | 0.739 | 0/27 |
| V1 Multi-label XGBoost | prefix 20 | 0.130 | 0.090 | 20/27 |
| V2 Multi-class LightGBM | 20초, 106/115 | 0.217 | 0.187 | 26/26 |
| V2 Multi-label LightGBM | 20초, 106/115 | 0.415 | 0.425 | 19/26 |
