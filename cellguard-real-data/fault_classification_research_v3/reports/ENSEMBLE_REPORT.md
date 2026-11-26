# 앙상블

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

가중치와 메타 모델은 train OOF 또는 미리 정한 비율만 사용한다.

| 모델 | 태스크 | macro F1 | 정상 오경보 |
|---|---:|---:|---:|
| single_ensemble_soft_voting | single | 0.282 | 19/19 |
| single_ensemble_hgb_logistic | single | 0.357 | 19/19 |
| single_ensemble_lgbm_catboost | single | 0.285 | 19/19 |
| single_ensemble_weighted_voting | single | 0.317 | 19/19 |
| compound_ensemble_lgbm_xgb | compound | 0.284 | 7/19 |
| compound_ensemble_lgbm_catboost | compound | 0.233 | 18/19 |
| compound_ensemble_et_lgbm | compound | 0.270 | 15/19 |
| compound_ensemble_weighted | compound | 0.224 | 19/19 |
| compound_ensemble_rank | compound | 0.035 | 0/19 |
| compound_ensemble_oof_stack | compound | 0.170 | 14/19 |
| compound_ensemble_chains | compound | 0.047 | 16/19 |
| compound_ensemble_catboost_mlp | compound | 0.220 | 19/19 |
| compound_ensemble_tree_tcn | compound | 0.178 | 19/19 |
| compound_ensemble_tree_gru | compound | 0.180 | 19/19 |
| compound_ensemble_tree_lstm | compound | 0.200 | 19/19 |
| compound_ensemble_tree_transformer | compound | 0.168 | 19/19 |
| compound_ensemble_hierarchy | compound | 0.160 | 19/19 |
| compound_ensemble_normal_gates | compound | 0.063 | 19/19 |
| single_ensemble_oof_stack | single | 0.245 | 19/19 |
| single_ensemble_tree_mlp | single | 0.280 | 19/19 |
