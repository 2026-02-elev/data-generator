# 데이터 감사

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

에피소드 772개. 분할 {'train': 541, 'val': 116, 'test': 115}. 클래스 {'LEAK': 109, 'ESR': 109, 'HEAT+LEAK': 67, 'NONE': 141, 'HEAT': 124, 'ESR+HEAT': 71, 'ESR+LEAK': 73, 'ESR+HEAT+LEAK': 78}. 단일 고장 분할 {'train': 331, 'val': 72, 'test': 80}.
SHA-256 bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073. 창이 만들어진 에피소드 765. 세션 32.
전류는 측정값으로 쓰지 않았다. pack_current_used=False.
부하 정렬 상태: {'pairs': 3652, 'loaded_pulses': 7116, 'loaded_utc_present': 0, 'slope_seconds_per_nano': 0.0010781274390132005, 'residual_std_s': 41116.28426917962, 'residual_p95_abs_s': 95139.97276254892, 'nano_monotonic_fraction': 0.9953437414407011, 'loaded_nano_inside_event_range': 1.0, 'status': 'NOT_RELIABLE', 'operational_load_features': 'excluded', 'reason': 'Load pulses have no UTC timestamp. A nano_ms map can be estimated from fault events, but train episodes without ESR have no pulses, so pulse presence would expose the ESR protocol.'}.
잔차 상태는 팀 저장 계수가 아니다: {'status': 'TRAIN_ONLY_SINGLE_REGIME', 'not_team_weights': True, 'regimes_fit': ['baseline_only'], 'missing_team_regimes': ['charge', 'discharge', 'transition'], 'use_current': False, 'train_baseline_rows': [16352, 16352, 16352, 16352]}.
관측 창 후보의 validation macro F1:

| 창(초) | macro F1 | 정상 오경보 | n |
|---|---:|---:|---:|
| 5 | 0.130 | 19 | 116 |
| 10 | 0.131 | 19 | 116 |
| 15 | 0.081 | 19 | 116 |
| 20 | 0.087 | 19 | 116 |
| 30 | 0.047 | 19 | 116 |
| 45 | 0.101 | 19 | 116 |
| 60 | 0.119 | 19 | 116 |

선택 창 10초, 선택 특징 F3. F8 단계 비율은 감사 전용이라 선택에서 제외한다.
공식 Test는 V1과 V2가 이미 사용했다.
