# RUL 예측구간

구간 방법은 내부 3겹에서만 골랐다. 포함률 0.949 이상인 방법 중 평균 너비가 가장 좁은 방법을 쓰고, 없으면 split conformal을 유지한다.

## 내부

| 모델 | 방법 | 포함률 | 평균 너비 |
|---|---|---:|---:|
| extra_trees_v1_base | split_conformal | 0.949 | 3956.2 |
| extra_trees_v1_base | cross_conformal | 0.965 | 4268.5 |
| extra_trees_v1_base | bin_conformal | 0.925 | 3126.6 |
| extra_trees_v1_base | quantile_hgb | 0.844 | 2896.5 |
| extra_trees_downweight_censored | split_conformal | 0.952 | 3143.3 |
| extra_trees_downweight_censored | cross_conformal | 0.963 | 3302.3 |
| extra_trees_downweight_censored | bin_conformal | 0.928 | 2744.7 |
| extra_trees_downweight_censored | quantile_hgb | 0.836 | 3081.7 |

내부에서 고른 방법은 `split_conformal`이다.

## 외부

| 모델 | 방법 | 포함률 | 평균 너비 |
|---|---|---:|---:|
| extra_trees_v1_base | split_conformal | 0.934 | 3640.0 |
| extra_trees_downweight_censored | split_conformal | 0.952 | 3346.7 |

채택 구간의 외부 포함률은 0.952, 평균 너비는 3346.7사이클이다. 같은 프로토콜의 V1 Extra Trees split conformal 포함률은 0.934, 너비는 3640이다.

보정 집합은 학습 셀의 20%이고 테스트 셀과 겹치지 않는다. 테스트 오차로 분위수를 맞추지 않았다. 구간을 넓혀 포함률만 올리는 방법은 너비 상한 4951 때문에 규칙에서 탈락한다.

참 RUL 구간별 포함률은 1.0, 0.9714285714285714, 0.8845070422535212이다. 배치별 포함률은 {'b1': 0.9553571428571429, 'b2': 0.9605734767025089, 'b3': 0.9438202247191011, 'b4': 0.9482758620689655}이다.
