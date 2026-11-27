# MLOps 호환

팀 단일 라벨 출력은 `probs`, `label`, `labels`, `classifier_type=single_label`, `probs_layout=softmax_classes`이다. 다중 라벨은 `classifier_type=multilabel`, `probs_layout=independent_faults`이고 비트 순서는 esr, leak, heat이다. 어댑터 테스트가 이 키를 확인한다.

연구 어댑터는 운영 서버와 모델 레지스트리에 연결하지 않았다. `ML_model`의 `release/cellguard-final-models`와 main은 수정하지 않았다.

LightGBM과 scikit-learn이 Raspberry Pi Zero 2 WH에서 실행되는지는 이 개발 PC에서 확인하지 않았다. 기록한 추론 시간은 개발 PC 측정이다.

| file | bytes |
| --- | --- |
| A0_softmax_mlp.json | 15261 |
| A1_hgb_logistic.joblib | 141609 |
| B0_multilabel_mlp.json | 15781 |
| B1_lightgbm.joblib | 433158 |
| B2_hardneg_lightgbm.joblib | 432539 |
| load_esr.json | 157 |
| residual.json | 1222 |
