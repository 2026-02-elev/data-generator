# PyTorch 모델

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

시계열 모델의 입력은 실제 샘플 순서 (창, 20, 8)이다. 32차원 요약을 시간축으로 바꾸지 않았다. 다중 라벨 출력은 sigmoid다.

| 모델 | 태스크 | macro F1 | 정상 오경보 |
|---|---:|---:|---:|
| single_torch_mlp | single | 0.132 | 19/19 |
| single_torch_deep_mlp | single | 0.125 | 19/19 |
| single_torch_residual_mlp | single | 0.162 | 19/19 |
| single_torch_layernorm_mlp | single | 0.206 | 19/19 |
| single_torch_attention_mlp | single | 0.109 | 19/19 |
| single_torch_branched | single | 0.118 | 19/19 |
| single_torch_cell_mean | single | 0.130 | 19/19 |
| single_torch_cell_max | single | 0.129 | 19/19 |
| single_torch_cell_attention | single | 0.130 | 19/19 |
| single_torch_seq_cnn | single | 0.157 | 19/19 |
| single_torch_seq_tcn | single | 0.180 | 19/19 |
| single_torch_seq_gru | single | 0.129 | 19/19 |
| single_torch_seq_lstm | single | 0.129 | 19/19 |
| single_torch_seq_cnn_gru | single | 0.129 | 19/19 |
| single_torch_seq_transformer | single | 0.220 | 14/19 |
| compound_torch_mlp | compound | 0.078 | 19/19 |
| compound_torch_deep_mlp | compound | 0.027 | 19/19 |
| compound_torch_residual_mlp | compound | 0.086 | 19/19 |
| compound_torch_layernorm_mlp | compound | 0.027 | 19/19 |
| compound_torch_attention_mlp | compound | 0.073 | 19/19 |
| compound_torch_branched | compound | 0.028 | 19/19 |
| compound_torch_cell_mean | compound | 0.057 | 19/19 |
| compound_torch_cell_max | compound | 0.047 | 19/19 |
| compound_torch_cell_attention | compound | 0.049 | 19/19 |
| compound_torch_seq_cnn | compound | 0.016 | 19/19 |
| compound_torch_seq_tcn | compound | 0.016 | 19/19 |
| compound_torch_seq_gru | compound | 0.016 | 19/19 |
| compound_torch_seq_lstm | compound | 0.050 | 19/19 |
| compound_torch_seq_cnn_gru | compound | 0.016 | 19/19 |
| compound_torch_seq_transformer | compound | 0.026 | 19/19 |
| compound_torch_bits_mlp_bce | compound | 0.029 | 19/19 |
| compound_torch_bits_mlp_weighted_bce | compound | 0.029 | 19/19 |
| compound_torch_bits_mlp_focal | compound | 0.041 | 19/19 |
| compound_torch_bits_mlp_asymmetric | compound | 0.029 | 19/19 |
| compound_torch_bits_deep_mlp_bce | compound | 0.029 | 19/19 |
| compound_torch_bits_residual_mlp_bce | compound | 0.029 | 19/19 |
| compound_torch_bits_layernorm_mlp_bce | compound | 0.029 | 19/19 |
| compound_torch_bits_attention_mlp_bce | compound | 0.029 | 19/19 |
| compound_torch_bits_branched_bce | compound | 0.029 | 19/19 |
| compound_torch_seq_bits_cnn | compound | 0.041 | 19/19 |
| compound_torch_seq_bits_tcn | compound | 0.043 | 19/19 |
| compound_torch_seq_bits_gru | compound | 0.046 | 19/19 |
| compound_torch_seq_bits_lstm | compound | 0.056 | 19/19 |
| compound_torch_seq_bits_cnn_gru | compound | 0.029 | 19/19 |
| compound_torch_seq_bits_transformer | compound | 0.042 | 19/19 |
