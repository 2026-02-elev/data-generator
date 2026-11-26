# 정상 오경보 분석

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

분석 대상은 validation이다. Test 오분류로 모델을 다시 맞추지 않았다.
LightGBM 비트 모델의 validation 오분류 80건. 임계값 0.9.
정상 오경보가 많은 모델은 아래 리더보드의 오경보 열에 그대로 적었다. 오경보가 높다고 이후 실험을 빼지 않았다.

| 모델 | exact | 8-class macro F1 | 3-label macro F1 | 정상 오경보 |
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
