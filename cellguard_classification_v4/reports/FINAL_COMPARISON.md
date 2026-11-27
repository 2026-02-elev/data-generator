# 최종 비교

직접 비교는 이번 실행에서 같은 에피소드, 같은 20샘플 창, 같은 17차원 셀 특징, 같은 잔차와 부하 ESR, 같은 엣지 점수 규칙을 쓴 모델만 해당한다. 이전 V1~V3와 2026-11-23 문서 수치는 REFERENCE_ONLY이며 그 차이로 개선율을 계산하지 않는다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.

## 단일 라벨 직접 비교, 테스트

| model | episodes | accuracy | macro F1 | NONE false alarms | false alarms | protocol |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 80 | 0.863 | 0.878 | 5/27 | 12 | integrated test, single episodes |
| A1 | 80 | 0.787 | 0.817 | 6/27 | 14 | integrated test, single episodes |

## 다중 라벨 직접 비교, 테스트

| model | episodes | exact match | 8-class macro F1 | NONE false alarms | false alarms | protocol |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 115 | 0.765 | 0.686 | 2/27 | 27 | integrated test, all episodes |
| B1 | 115 | 0.791 | 0.718 | 1/27 | 17 | integrated test, all episodes |
| B2 | 115 | 0.739 | 0.651 | 1/27 | 21 | integrated test, all episodes |

## 재학습 기준선 대비 테스트 차이

| model | exact match delta | macro F1 delta | ESR+LEAK F1 delta | NONE false alarms |
| --- | --- | --- | --- | --- |
| B0 | 0.000 | 0.000 | 0.000 | 2/27 vs 2/27 |
| B1 | 0.026 | 0.032 | -0.229 | 1/27 vs 2/27 |
| B2 | -0.026 | -0.035 | -0.414 | 1/27 vs 2/27 |

paired bootstrap: `{"single": {"unit": "session", "n": 80, "n_sessions": 16, "mean_exact_match_difference": -0.075, "ci95": [-0.13253012048192772, -0.02738800444279897], "ci_includes_zero": false, "superiority_claimed": false, "direction": "challenger_minus_baseline"}, "multi": {"unit": "session", "n": 115, "n_sessions": 16, "mean_exact_match_difference": -0.02608695652173913, "ci95": [-0.08696707471506965, 0.029717971797179703], "ci_includes_zero": true, "superiority_claimed": false, "direction": "challenger_minus_baseline"}}`

신뢰구간이 0을 포함하거나 표본이 한 세션에 묶여 있으면 통계적 우월성을 주장하지 않는다.

## 역사적 참고

| study | comparison | protocol | n | accuracy or exact | macro F1 | NONE false alarms |
| --- | --- | --- | --- | --- | --- | --- |
| V2 single HGB | REFERENCE_ONLY | causal window, not the team edge replay | 73 | 0.384 | 0.338 | 26/26 |
| V2 compound LightGBM file | REFERENCE_ONLY | V2 summary experiment_b_test | 106 | 0.217 | 0.187 | 26/26 |
| V3 single_ensemble_hgb_logistic | REFERENCE_ONLY | V3 10 s F3 protocol | 75 | 0.267 | 0.243 | 26/26 |
| V3 compound_hard_negative_lightgbm | REFERENCE_ONLY | V3 10 s F3 protocol | 108 | 0.389 | 0.308 | 10/26 |
| V3 frozen sticky-3 | REFERENCE_ONLY | rescore, not a new model | 108 | 0.324 | 0.280 | 19/26 |
| V1 prefix-20 | REFERENCE_ONLY | cellguard-real-data\fault_classification_research\reports\FINAL_COMPARISON_REPORT.md | — | see V1 report | see V1 report | see V1 report |

V1 보고서의 단일 라벨 선정 Logistic 테스트는 accuracy 0.275, macro F1 0.251, 정상 오경보 16/27이다. 조건은 prefix-20이다. 2026-11-23 문서의 다중 라벨 테스트는 exact match 0.800, macro F1 0.739, 정상 오경보 0/27, ESR+LEAK recall 27.3%이다. 그 값은 원본 저장 모델의 문서 수치이고 이번 재학습 결과가 아니다.
