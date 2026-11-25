# 고장 분류 V2

V1 networks used sqrt class weights and sqrt sample weights together, stopped on the tail of the same development rows, and took argmax. Official validation has no LEAK rows, so a low normal threshold floods false alarms.

Last 16 same-run samples of four voltages and four temperatures ending at the window target. The 44 aggregate features are not reshaped into a fake sequence.

개발 런 2개 중 첫 런으로 맞추고 둘째 런에서 하이퍼파라미터와 정상 임계값을 골랐다. 그 다음 두 런으로 다시 맞추고 내부 홀드아웃은 한 번만 계산했다. 테스트는 계산하지 않았다.

| 모델 | 내부 Macro F1 | 검증 정상 오경보 | LEAK onset |
|---|---:|---:|---:|
| 저장 hgb_logistic_average | 0.8461 | 0.0138 | 1.0 |
| xgboost_depth6 | 0.8012 | 0.0194 | 1.0 |
| lightgbm_depth6 | 0.7866 | 0.0114 | 1.0 |
| catboost_depth4 | 0.7813 | 0.0306 | 1.0 |
| linear_svm_C10.0 | 0.6394 | 0.0427 | 1.0 |
| rbf_svm_subsample_4000 | 0.3243 | 0.0802 | 0.0 |
| retrained_hgb_logistic_average | 0.8320 | 0.0121 | 1.0 |
| mlp32_ce | 0.4864 | 0.1245 | 1.0 |
| layernorm_ce | 0.7138 | 0.0805 | 1.0 |
| residual_ce | 0.7059 | 0.0744 | 1.0 |
| layernorm_focal | 0.6946 | 0.1042 | 1.0 |
| gru | 0.2440 | 0.0368 | 0.0 |
| lstm | 0.2796 | 0.0336 | 0.0 |
| tcn | 0.2412 | 0.0350 | 0.0 |
| blend_hgb_xgboost_depth6 | 0.8012 | 0.0194 | 1.0 |
| blend_hgb_lightgbm_depth6 | 0.7971 | 0.0117 | 1.0 |
| blend_hgb_catboost_depth4 | 0.7799 | 0.0161 | 1.0 |
| blend_hgb_layernorm_ce | 0.7604 | 0.0145 | 1.0 |
| stack_meta_fit_on_dev2 | 0.7790 | 0.0105 | 1.0 |

새 모델 중 규칙상 비교 1위는 `retrained_hgb_logistic_average`이다. 채택은 `hgb_logistic_average`이다. 기준선을 넘었는지는 False이다.

원본 MLOps MLP 가중치는 없다. mlp32는 44개 팩 창 특징을 쓰는 재구현이다. SVM은 scikit-learn이다. XGBoost, LightGBM, CatBoost는 이번 가상환경에 설치해 학습했다.

분류 신경망은 교차엔트로피와 focal loss를 개발 런에서만 비교했다. RUL 신경망의 손실은 내부 3겹에서 mse, huber, log1p 중 골랐고 그 기록은 torch_loss.json에 있다.
