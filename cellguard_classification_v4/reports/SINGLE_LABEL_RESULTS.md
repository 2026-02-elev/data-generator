# 단일 라벨 결과

A0는 팀 softmax MLP 구조와 `fit_mlp`를 정상 및 단일 고장 에피소드에서 재학습한 기준선이다. A1은 같은 셀 특징에 맞춘 HGB(`max_iter=60`, `max_depth=6`)와 균형 로지스틱의 확률 평균이다. 이전 32차원 또는 44차원 가중치는 연결하지 않았다.

선정은 검증 통합 에피소드 macro F1이다. 선택된 모델은 `A1`이다. 테스트 채택 상태는 `NO_IMPROVEMENT`이고 유지 모델은 `A0`이다.

## 검증, 통합 시스템

| model | episodes | accuracy | macro F1 | NONE false alarms | false alarms | protocol |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 72 | 0.875 | 0.897 | 5/19 | 12 | integrated validation |
| A1 | 72 | 0.917 | 0.942 | 2/19 | 8 | integrated validation |

## 테스트, 통합 시스템

| model | episodes | accuracy | macro F1 | NONE false alarms | false alarms | protocol |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 80 | 0.863 | 0.878 | 5/27 | 12 | integrated test, single episodes |
| A1 | 80 | 0.787 | 0.817 | 6/27 | 14 | integrated test, single episodes |

## 테스트, 분류기 채널만

잔차와 부하 ESR을 끈 상태다. 분류기는 여전히 leak와 heat만 보고한다.

| model | episodes | accuracy | macro F1 | NONE false alarms | false alarms | protocol |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 80 | 0.713 | 0.616 | 5/27 | 11 | classifier channel |
| A1 | 80 | 0.662 | 0.576 | 6/27 | 13 | classifier channel |

## 창 단위 분류기

| model | split | n | accuracy | macro F1 | weighted F1 |
| --- | --- | --- | --- | --- | --- |
| A0 | val | 47834 | 0.994 | 0.644 | 0.994 |
| A1 | val | 47834 | 0.990 | 0.600 | 0.990 |
| A0 | test | 52659 | 0.990 | 0.618 | 0.990 |
| A1 | test | 52659 | 0.985 | 0.587 | 0.985 |

테스트 창에서 ESR 지원 개수는 0이다. 핀한 창 필터는 라벨이 최소 5샘플 동안 같아야 창을 남긴다. ESR 라벨은 부하 측정 시점에만 켜지므로 이 필터를 통과한 ESR 창이 없다. 따라서 단일 라벨 분류기는 ESR을 학습하지 못했고, 통합 점수의 ESR 탐지는 고정된 부하 ESR 판정에서 나온다. 창 단위 macro F1은 지원이 없는 ESR 클래스를 0으로 포함한다.

테스트 혼동행렬은 선정 모델 `A1`의 통합 결과다.

| class | support | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| NONE | 27 | 0.840 | 0.778 | 0.808 |
| ESR | 16 | 1.000 | 0.625 | 0.769 |
| LEAK | 22 | 0.769 | 0.909 | 0.833 |
| HEAT | 15 | 0.923 | 0.800 | 0.857 |
| ESR+LEAK | 0 | 0.000 | — | — |
| ESR+HEAT | 0 | 0.000 | — | — |
| HEAT+LEAK | 0 | 0.000 | — | — |
| ESR+HEAT+LEAK | 0 | — | — | — |

추론 시간은 개발 PC에서 창 하나당 초이며 Raspberry Pi 실측이 아니다.

| model | seconds per window |
| --- | --- |
| A0 | 1.09641e-06 |
| A1 | 1.46207e-05 |

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.
