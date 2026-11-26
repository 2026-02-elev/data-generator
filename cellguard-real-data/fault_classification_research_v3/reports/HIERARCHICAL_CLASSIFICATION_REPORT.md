# 계층 분류

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

Stage 1은 정상과 고장을 나누고, Stage 2는 고장 비트를 예측한다. 계층 구조는 복합 고장 태스크의 내부 모델이다.

| 모델 | 8-class macro F1 | 정상 오경보 |
|---|---:|---:|
| hierarchy_lightgbm_hard | 0.291 | 13/19 |
| hierarchy_stage2_all_episodes | 0.234 | 12/19 |
| hierarchy_lightgbm_soft | 0.234 | 11/19 |
| compound_ensemble_hierarchy | 0.160 | 19/19 |
| hierarchy_stage1_xgboost_hard | 0.123 | 19/19 |
| hierarchy_stage1_catboost_hard | 0.093 | 19/19 |
| hierarchy_stage2_fault_only | 0.080 | 19/19 |
| hierarchy_stage1_logistic_hard | 0.068 | 19/19 |
| hierarchy_stage1_gru_hard | 0.060 | 19/19 |
| hierarchy_count_head | 0.052 | 19/19 |
| hierarchy_stage1_random_forest_hard | 0.029 | 19/19 |
| hierarchy_stage1_extra_trees_hard | 0.029 | 19/19 |
| hierarchy_stage1_hist_gradient_boosting_hard | 0.029 | 19/19 |
| hierarchy_stage1_mlp_hard | 0.029 | 19/19 |
| hierarchy_stage1_tcn_hard | 0.029 | 19/19 |
| hierarchy_joint_binary_multilabel | 0.029 | 19/19 |
