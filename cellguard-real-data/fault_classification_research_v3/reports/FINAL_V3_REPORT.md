# CellGuard V3 최종 보고

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

단일 목표 accuracy 0.90, macro F1 0.85, 정상 오경보 0, 고장 recall 0.85. 복합 목표 exact match 0.85, 8-class macro F1 0.80, 3-label macro F1 0.90. 검증 1위만으로 이 목표를 달성했다고 쓰지 않는다. Test 수치는 finalist_summary와 frozen_summary에 있는 값만 사용한다.

검증 단일 1위 `single_ensemble_hgb_logistic`. 검증 복합 1위 `compound_hard_negative_lightgbm`.
최종 후보는 `configs/frozen_finalists.json`이다. Test는 그 다음에 열었다.
1차 고정 테스트는 `results/test/frozen_summary.json`, 후보 테스트는 `results/test/finalist_summary.json`이다.

단일 검증 상위:

| 모델 | accuracy | macro F1 | 정상 오경보 |
|---|---:|---:|---:|
| single_ensemble_hgb_logistic | 0.431 | 0.357 | 19/19 |
| optuna_single_hist_gradient_boosting | 0.417 | 0.347 | 19/19 |
| single_hierarchy_anomaly_3class | 0.375 | 0.333 | 19/19 |
| single_multiclass_hist_gradient_boosting | 0.389 | 0.333 | 19/19 |
| single_ensemble_weighted_voting | 0.431 | 0.317 | 19/19 |
| single_multiclass_lightgbm | 0.403 | 0.313 | 19/19 |
| single_ensemble_lgbm_catboost | 0.375 | 0.285 | 19/19 |
| single_ensemble_soft_voting | 0.375 | 0.282 | 19/19 |

복합 검증 상위:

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

## Test

후보를 validation에서 고정한 뒤 한 번 계산했다. 창이 없는 에피소드는 정답으로 세지 않았다.

| 역할 | 모델 | n | exact 또는 accuracy | macro F1 | 3-label macro F1 | 정상 오경보 |
|---|---|---:|---:|---:|---:|---:|
| 단일 최고 / 균형 | HGB + Logistic | 75/80 | 0.267 | 0.243 | 0.324 | 26/26 |
| 단일 오경보 최소 | Temporal Transformer | 75/80 | 0.187 | 0.080 | 0.107 | 26/26 |
| 복합 최고 | Hard-negative LightGBM | 108/115 | 0.389 | 0.308 | 0.597 | 10/26 |
| 복합 오경보 최소 | PCA gate | 108/115 | 0.269 | 0.122 | 0.149 | 2/26 |
| 복합 균형 | 5연속 LightGBM | 108/115 | 0.380 | 0.203 | 0.503 | 6/26 |
| 1차 고정 규칙 | LightGBM sticky 3, 임계값 0.9/0.8/0.9 | 108/115 | 0.324 | 0.280 | 0.647 | 19/26 |

Hard-negative LightGBM의 test 비트는 ESR 38/39, HEAT 24/38, LEAK 10/48이다. ESR+LEAK 조합은 1/10이다. 3-label macro F1 0.597과 8-class macro F1 0.308은 다른 지표다.

채택 가능한 모델은 없다. 정상 오경보 목표와 정확도 목표를 동시에 만족한 결과가 이 기록에 없기 때문이다.
