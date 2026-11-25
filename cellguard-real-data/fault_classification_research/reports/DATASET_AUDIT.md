# 데이터셋 검증

정답은 회로에 명령으로 주입한 고장 조합이다. 자연 발생한 물리 고장을 독립적으로 검증한 결과가 아니다.

데이터는 ZIP 안의 gzip JSONL을 디스크에 다시 풀지 않고 스트리밍했다. SHA-256은 `bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073`이다. 로컬 경로와 원본 압축 파일은 저장소에 넣지 않았다.

## 레코드 수

| 레코드 | 파일 | 이 연구 |
|---|---:|---:|
| meta | 1 | 1 |
| telemetry | 176,005 | 176,005 |
| diagnostic | 51,089 | 51,089 |
| fault_event | 5,365 | 5,365 |
| episode_start / episode_result | 772 / 772 | 772 / 772 |
| loaded_sample | 7,116 | 7,116 |

전압이 비어 있는 telemetry 3건은 세지 않고 버렸다. 0으로 대체하지 않았다. 에피소드는 772개다.

## 클래스와 분할

`label.episode_class`와 `label.split`을 그대로 썼다. 개수는 README 및 2026-11-23 보고와 같다.

| 클래스 | 전체 | Train | Validation | Test |
|---|---:|---:|---:|---:|
| NONE | 141 | 95 | 19 | 27 |
| ESR | 109 | 68 | 25 | 16 |
| HEAT | 124 | 94 | 15 | 15 |
| LEAK | 109 | 74 | 13 | 22 |
| ESR+HEAT | 71 | 51 | 14 | 6 |
| ESR+LEAK | 73 | 54 | 8 | 11 |
| HEAT+LEAK | 67 | 52 | 7 | 8 |
| ESR+HEAT+LEAK | 78 | 53 | 15 | 10 |

Train 541, validation 116, test 115. 같은 에피소드가 두 분할에 들어가지 않는다. 단일 고장과 NONE만 남기면 train 331, validation 72, test 80이다.

Train 안에서 클래스별 시작·종료 시각은 2026-11-18T07:08부터 2026-11-20T02:55까지 서로 겹친다. 클래스가 한 덩어리로만 모여 있지는 않다.

## episode_shape와 episode_class

고장 클래스는 shape와 일치한다. ESR/HEAT/LEAK는 `single`, 두 개 이상 조합은 `compound`다.

NONE 141개 중 137개는 shape `none`이다. Test의 NONE 4개는 shape가 `single` 3개, `compound` 1개이고 `episode_fault_cells`는 비어 있다. 주 라벨은 `episode_class`이므로 이 4개는 NONE으로 두었다. 주입 계획 필드는 모델 입력으로 읽지 않았다.

## 운영 정보와 프로토콜 차이

`pack_current_a`는 입력에서 제외했다. 전류 0으로 두지 않았다.

Train에서 부하 펄스 평균 개수는 ESR이 포함된 클래스에서 약 20이고, NONE, LEAK, HEAT, HEAT+LEAK에서는 0이다. 펄스가 있는 에피소드의 timestamp는 null이라 텔레메트리 시각과 맞출 수 없었다. 그래서 인과 특징의 부하 강하는 쓰지 않았다. 펄스 유무 자체는 ESR 주입 절차를 드러낸다.

Train의 active 샘플 수 평균은 클래스마다 다르다. NONE 20.1, ESR 39.9, HEAT 34.0, LEAK 64.3, ESR+HEAT 40.8, ESR+LEAK 69.2, HEAT+LEAK 64.4, ESR+HEAT+LEAK 69.7이다. active 길이 하나만 넣은 HistGradientBoosting의 validation 8-class macro F1은 0.497이다. 주입 구간 길이는 정답에 대한 정보를 갖고 있다. 이 값은 모델 입력이 아니다.

이 test는 팀 보고서에서 이미 사용된 분할이다. 새로운 완전 독립 테스트가 아니다.
