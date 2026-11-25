# 실험 상태

- `rul_feature_ablation`: COMPLETED
- `rul_extra_trees_search`: COMPLETED
- `rul_outer_extra_trees_v1_base`: COMPLETED
- `rul_outer_extra_trees_downweight_censored`: COMPLETED
- `rul_outer_random_forest`: COMPLETED
- `rul_outer_lightgbm`: COMPLETED
- `rul_outer_xgboost`: COMPLETED
- `rul_outer_catboost`: COMPLETED
- `rul_outer_torch_mlp`: COMPLETED
- `rul_outer_torch_residual`: COMPLETED
- `rul_outer_torch_gru`: COMPLETED
- `rul_outer_torch_lstm`: COMPLETED
- `rul_outer_torch_tcn`: COMPLETED
- `rul_outer_weibull_aft`: COMPLETED
- `rul_selection`: COMPLETED
- `fault_xgboost_depth6`: COMPLETED
- `fault_lightgbm_depth6`: COMPLETED
- `fault_catboost_depth4`: COMPLETED
- `fault_linear_svm_C10.0`: COMPLETED
- `fault_rbf_svm_subsample_4000`: COMPLETED
- `fault_retrained_hgb_logistic_average`: COMPLETED
- `fault_mlp32_ce`: COMPLETED
- `fault_layernorm_ce`: COMPLETED
- `fault_residual_ce`: COMPLETED
- `fault_layernorm_focal`: COMPLETED
- `fault_gru`: COMPLETED
- `fault_lstm`: COMPLETED
- `fault_tcn`: COMPLETED
- `fault_blend_hgb_xgboost_depth6`: COMPLETED
- `fault_blend_hgb_lightgbm_depth6`: COMPLETED
- `fault_blend_hgb_catboost_depth4`: COMPLETED
- `fault_blend_hgb_layernorm_ce`: COMPLETED
- `fault_stack_meta_fit_on_dev2`: COMPLETED
- `fault_selection`: COMPLETED
- `residual_persistence`: COMPLETED
- `residual_ridge`: COMPLETED
- `residual_random_forest`: COMPLETED
- `residual_extra_trees`: COMPLETED
- `residual_xgboost`: COMPLETED
- `residual_lightgbm`: COMPLETED
- `residual_catboost`: COMPLETED
- `residual_torch_v1_recipe`: COMPLETED
- `residual_torch_scaled`: COMPLETED
- `residual_gru`: COMPLETED
- `residual_tcn`: COMPLETED
- `residual_selection`: COMPLETED

Optuna는 설치했지만 탐색 횟수를 미리 12개로 고정했으므로 결과를 본 뒤 탐색을 늘리지 않았다. 점수 탐색은 그 12개 설정이다.

SVM은 추가 라이브러리 없이 scikit-learn으로 학습했다.
