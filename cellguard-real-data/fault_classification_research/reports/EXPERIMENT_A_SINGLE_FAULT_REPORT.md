# 실험 A — 단일 고장

대상은 NONE, ESR, LEAK, HEAT다. 복합 에피소드는 빼었다. Train 331, validation 72, test 80. 관측은 모든 모델이 같은 `causal_prefix20`이다. 선정 규칙은 validation 에피소드 macro F1이고, 동점이면 NONE 오경보가 적은 쪽이다. Test는 그 다음에 한 번 계산했다. Test가 더 좋은 모델로 바꾸지 않았다.

정답은 명령 주입이다. 자연 고장에 대한 검증이 아니다.

## 저장된 가중치

팀 softmax MLP, 팀 멀티라벨 MLP는 BLOCKED다. `origin/main` `a52040d`에 가중치가 없다. 이전 HGB+Logistic 저장본은 44차원 창 계약이라 INCOMPATIBLE이다.

2026-11-23 문서의 단일 고장 80개 중 71개(88.75%)는 edge replay 참고값이다. 아래 표와 관측 조건이 다르므로 개선율을 계산하지 않았다.

## 같은 조건 재학습

선정 모델은 Logistic Regression이다. Validation macro F1 0.3429. Test 정확도 22/80 = 0.275, macro F1 0.2514, NONE 오경보 16/27.

| 클래스 | Precision | Recall | 맞춘 수 |
|---|---:|---:|---:|
| NONE | 0.355 | 11/27 | 11 |
| ESR | 0.190 | 4/16 | 4 |
| LEAK | 0.294 | 5/22 | 5 |
| HEAT | 0.182 | 2/15 | 2 |

같은 데이터로 다시 학습한 HGB+Logistic 평균은 validation macro F1 0.2625, test 정확도 0.2625, macro F1 0.2500, NONE 오경보 19/27이다. Validation 기준으로 Logistic보다 낮아 선정하지 않았다.

Validation 1위 다음 후보는 Linear SVM 0.3317, focal MLP 0.3012다. Test macro F1이 가장 높은 모델은 Gradient Boosting 0.301이지만 validation은 0.2431라서 선정하지 않았다. PyTorch 모델은 validation에서 Logistic보다 낮았다. OOF 스택도 0.2039로 낮았다.

이 관측 길이에서는 단일 고장 분류가 팀 보고서의 edge replay 참고값에 닿지 않는다. 그 사실을 성능 개선으로 바꾸지 않는다.
