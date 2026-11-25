# 최종 비교

정답은 회로 명령으로 주입한 고장 조합이다. 자연 발생한 물리 고장에 대한 독립 검증이 아니다. 이 test 분할은 팀 보고서에서 이미 쓰였다.

운영 비교는 모두 처음 20개 active 샘플이다. 주입 종료 시점의 높은 점수는 구간 길이가 클래스마다 달라서 만든 결과라 이 표에 개선으로 넣지 않는다. 그 감사 수치는 `results_end_of_active_audit`와 특징 보고서에 있다.

## 단일 고장

저장된 팀 가중치는 없다. 칸이 비어 있는 것이 아니라 평가가 막힌 것이다.

| 모델 | Accuracy | Macro F1 | ESR Recall | LEAK Recall | HEAT Recall | 정상 오경보 | 조건 |
|---|---:|---:|---:|---:|---:|---:|---|
| 팀 기존 MLP 저장 가중치 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 가중치 없음 |
| 팀 최신 Softmax 저장 가중치 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 가중치 없음 |
| 팀 최신 Multi-label 저장 가중치 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 가중치 없음 |
| 이전 HGB 저장 가중치 | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | 44차원 창 |
| 이전 HGB+Logistic 저장 가중치 | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | INCOMPATIBLE | 44차원 창 |
| 재학습 HGB+Logistic | 0.263 | 0.250 | 4/16 | 2/22 | 7/15 | 19/27 | prefix-20, 331개 재학습 |
| 실험 A 선정 Logistic | 0.275 | 0.251 | 4/16 | 5/22 | 2/15 | 16/27 | validation으로 선정 |
| 실험 B 선정 모델을 같은 80개에 적용 | 0.175 | 0.193 | 4/16 | 0/22 | 3/15 | 20/27 | 학습 범위가 772개로 다름 |

재학습 HGB+Logistic은 validation macro F1 0.263으로 Logistic 0.343보다 낮아 선정하지 않았다. 2026-11-23 문서의 71/80은 edge replay 참고값이며 이 표의 개선 분모가 아니다.

## 복합 고장

| 모델 | Exact Match | 8-class Macro F1 | ESR Recall | LEAK Recall | HEAT Recall | NONE 오경보 |
|---|---:|---:|---:|---:|---:|---:|
| 팀 최신 main 저장 시스템 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED |
| 2026-11-23 edge replay 참고 | 0.800 | 0.739 | 38/43 | 38/51 | 38/39 | 0/27 |
| 멀티클래스 validation 승자 Linear SVM | 0.104 | 0.106 | 19/43 | 14/51 | 19/39 | 23/27 |
| 멀티라벨 선정 XGBoost | 0.130 | 0.090 | 22/43 | 5/51 | 9/39 | 20/27 |
| 최적 PyTorch | 선정 안 됨 | validation 0.128 이하 | — | — | — | — |
| HGB+Logistic / OOF | 선정 안 됨 | validation 0.137 / 0.077 | — | — | — | — |

ESR/LEAK/HEAT recall은 라벨 단위다. 8-class macro F1과 3-label macro F1은 다르다. 참고 행과 선정 행의 관측이 다르므로 둘의 차이를 개선율로 쓰지 않는다.

## 조합별 건수

| 클래스 | 팀 edge replay 참고 | prefix-20 선정 모델 | 선정 모델 성공 |
|---|---:|---:|---:|
| ESR+LEAK | 3/11 | 1/11 | 1 |
| ESR+HEAT | 4/6 | 0/6 | 0 |
| HEAT+LEAK | 8/8 | 0/8 | 0 |
| ESR+HEAT+LEAK | 6/10 | 0/10 | 0 |

팀 열은 2026-11-23 문서의 참고 건수다. 같은 에피소드 집합이어도 관측과 결합 시스템이 다르다.

## 질문

1. 이전 HGB+Logistic 저장 가중치는 이번 계약에 맞지 않아 팀 최신 모델과 같은 데이터에서 비교하지 못했다. 같은 prefix-20 조건으로 다시 학습하면 validation에서 Logistic보다 낮다.
2. 같은 331개로 다시 학습한 단일 고장 모델 중 validation 1위는 Logistic이다.
3. Validation에서는 멀티라벨이 멀티클래스보다 높다. Test 8-class macro F1은 둘 다 0.1 근처이고, 멀티클래스 Linear SVM이 0.106으로 선정 모델 0.090보다 조금 높다. 그 차이로 모델을 바꾸지 않았다.
4. 팀 PyTorch 가중치는 없어 구조 우열을 그 네트워크 기준으로 말하지 못한다. 이 32차원 입력에서 학습한 PyTorch 변종은 선형·트리 모델보다 validation이 낮다.
5. 이 입력에서는 머신러닝 모델이 PyTorch 모델보다 validation이 높다.
6. HGB+Logistic 평균과 OOF 스택은 validation에서 단일 모델보다 높지 않다. 앙상블이 성능을 올리지 못했다.
7. ESR+LEAK는 1/11이다. 이 관측에서는 개선되었다고 말할 수 없다.
8. 실험 B 선정 모델을 단일 고장 80개에 적용한 정확도 0.175는 실험 A 0.275보다 낮다. 학습 데이터와 알고리즘이 다르다.
9. 정상 오경보는 늘었다. 실험 A 16/27, 실험 B 20/27이다. 팀 참고 0/27은 다른 시스템이다.
10. 최종 모델은 기존 셀 단위 API와 호환되지 않는다. 팩 조합을 셀에 할당하지 않았다.

목표 macro F1 0.80과 exact match 85%는 달성하지 못했다. 20초 초반 관측만으로 이 주입 프로토콜의 고장 조합이 분리되지 않았고, 구간 전체를 보면 길이 정보가 점수를 끌어올린다.
