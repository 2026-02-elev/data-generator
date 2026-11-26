# 이상 탐지 게이트

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

정상 학습 창만으로 기준을 맞췄다. 게이트를 통과하지 못한 창의 고장 비트는 0으로 둔다.

| 모델 | macro F1 | 정상 오경보 | 상태 |
|---|---:|---:|---:|
| anomaly_isolation_forest | 0.123 | 12/19 | COMPLETED |
| anomaly_one_class_svm | 0.279 | 13/19 | COMPLETED |
| anomaly_elliptic | 0.068 | 5/19 | COMPLETED |
| anomaly_lof | 0.297 | 13/19 | COMPLETED |
| anomaly_pca | 0.119 | 0/19 | COMPLETED |
| anomaly_ridge | 0.200 | 1/19 | COMPLETED |
| single_hierarchy_anomaly_3class | 0.333 | 19/19 | COMPLETED |
| anomaly_dense_autoencoder_lgbm | 0.081 | 19/19 | COMPLETED |
| anomaly_dense_autoencoder_ensemble | 0.087 | 19/19 | COMPLETED |
| anomaly_denoising_autoencoder_lgbm | 0.069 | 19/19 | COMPLETED |
| anomaly_denoising_autoencoder_ensemble | 0.111 | 19/19 | COMPLETED |
| anomaly_vae_autoencoder_lgbm | 0.084 | 19/19 | COMPLETED |
| anomaly_vae_autoencoder_ensemble | 0.093 | 19/19 | COMPLETED |
| anomaly_lstm_autoencoder_lgbm | 0.178 | 17/19 | COMPLETED |
| anomaly_lstm_autoencoder_ensemble | 0.166 | 17/19 | COMPLETED |
| anomaly_tcn_autoencoder_lgbm | 0.169 | 17/19 | COMPLETED |
| anomaly_tcn_autoencoder_ensemble | 0.170 | 17/19 | COMPLETED |
| anomaly_persistence_ewma_lgbm | 0.073 | 12/19 | COMPLETED |
| anomaly_persistence_ewma_ensemble | 0.112 | 12/19 | COMPLETED |
| anomaly_robust_z_lgbm | 0.054 | 19/19 | COMPLETED |
| anomaly_robust_z_ensemble | 0.092 | 19/19 | COMPLETED |
