# 보정, 임계값, 시간 판정

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

보정기는 train 내부 OOF에 맞췄다. 임계값과 시간 규칙은 validation에서 골랐다. 사후 다수결은 운영 성능이 아니다.

| 모델 | macro F1 | 정상 오경보 |
|---|---:|---:|
| temporal_immediate | 0.041 | 19/19 |
| temporal_sticky_2 | 0.206 | 19/19 |
| temporal_sticky_3 | 0.291 | 13/19 |
| temporal_sticky_5 | 0.278 | 3/19 |
| temporal_sticky_7 | 0.194 | 1/19 |
| temporal_k3_of_5 | 0.182 | 14/19 |
| temporal_per_fault_1_3_5 | 0.075 | 19/19 |
| temporal_ewma | 0.051 | 19/19 |
| temporal_moving_average | 0.035 | 0/19 |
| temporal_moving_median | 0.035 | 0/19 |
| temporal_hysteresis | 0.179 | 17/19 |
| temporal_first_stable | 0.255 | 13/19 |
| temporal_cusum | 0.098 | 19/19 |
| temporal_majority_posthoc | 0.036 | 0/19 |
| temporal_mean_posthoc | 0.035 | 0/19 |
| temporal_max_posthoc | 0.041 | 19/19 |
| temporal_suppress_60s | 0.035 | 0/19 |
| calibration_platt | 0.260 | 16/19 |
| calibration_isotonic | 0.250 | 18/19 |
| calibration_beta | 0.229 | 17/19 |
| calibration_temperature | 0.234 | 12/19 |
| calibration_margin | 0.234 | 12/19 |
| calibration_count_constraint | 0.152 | 19/19 |
| calibration_abstention | 0.029 | 19/19 |

임계값 격자 파일은 `results/threshold_search.json`이다.
