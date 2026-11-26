# 단일 고장 모델 비교

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

지표는 validation이다. 1위는 `single_ensemble_hgb_logistic`.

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
| single_ensemble_tree_mlp | 0.389 | 0.280 | 19/19 |
| single_multiclass_random_forest | 0.347 | 0.273 | 19/19 |
| single_multiclass_gradient_boosting | 0.333 | 0.268 | 19/19 |
| single_multiclass_xgboost | 0.319 | 0.261 | 19/19 |
| single_multiclass_qda | 0.278 | 0.257 | 17/19 |
| single_multiclass_decision_tree | 0.375 | 0.254 | 19/19 |
| single_multiclass_bagging | 0.306 | 0.253 | 19/19 |

이전에 보고된 수치는 관측이 다르다.

| 모델 | 관측 | accuracy | macro F1 | 정상 오경보 |
|---|---:|---:|---:|---:|
| 팀 문서 참고 | 참고 | 71/80 | — | — |
| V1 Logistic | prefix 20 | 0.275 | 0.251 | 16/27 |
| V2 HistGradientBoosting | 20초, 73/80 | 0.384 | 0.338 | 26/26 |
