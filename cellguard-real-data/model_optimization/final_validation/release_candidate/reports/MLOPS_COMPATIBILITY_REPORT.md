# MLOps 호환성

로컬 저장소 `D:\Github repos\mlops_backend`는 읽기만 했다. 그 저장소의 파일은 수정하지 않았고 제출 패키지에 복사하지 않았다.

## 기존 계약

RUL 요청은 `RulRequest`이다. 필드는 `cycle`, `capacitance_f`, `esr_ohm`이고 세 길이가 같아야 한다. 최소 길이는 `MIN_POINTS` 13이다. `POST /predict/rul`은 운영 레지스트리의 `model.pkl`을 `rul.predict`에 넘긴다.

기존 반환은 `rul_cycles`, `interval_95`, `soh_pct`, `esr_ratio`, `current_cycle`이다. `interval_95`는 예측 평균 ± 1.96 표준편차이고 하한만 0으로 자른다. 모델 종류는 `rul_gpr`이고 특징은 5개다.

분류 엣지 참조는 셀당 17개 특징으로 `17 → 32 ReLU → 4`이다. 서버 파이프라인도 그 가중치 형식이다. 잔차 엣지 참조는 mV 잔차 표준편차와 온도 통계를 쓴다. 이번에 채택한 Ridge npz와 같은 파일이 아니다.

## 비교

| 대상 | 기존 MLOps | 신규 모델 | 호환 | 필요한 변경 |
|---|---|---|---|---|
| ② 전압 | 엣지 잔차 모듈과 서버 잔차 파이프. 운영 탐지기는 지속 잔차 + 온도 상승 | Ridge α=0.1, 14→4 전압 | 불가 | 전압 모델과 탐지기를 분리해 등록. Ridge 잔차를 GPR식 표준편차나 기존 mV 임계값으로 바꾸지 않음 |
| ③ 고장 분류 | 17차원 MLP, softmax | 44차원 HGB와 logistic의 확률 평균 | 불가 | 팩 창 특징 생성, 두 모델 로딩, 클래스 순서 정렬이 있는 새 버전. 엣지 `mlp_forward`에 넣지 않음 |
| ⑤ RUL | GPR, 특징 5개, `interval_95 = mean ± 1.96 std` | Extra Trees 14개 특징, split conformal | 불가 | 특징 6–14 계산과 conformal 파일. 표준편차 필드를 비워 둠 |

같은 sklearn 계열이라는 이유만으로 호환된다고 보지 않는다. GPR 표준편차와 conformal 반너비는 같은 값이 아니다. conformal 너비로 표준편차를 만들지 않는다.

## 어댑터

운영 코드 밖에 다음 파일을 두었다.

- `integration/rul_adapter.py`
- `integration/classifier_adapter.py`
- `integration/residual_adapter.py`
- `integration/compatibility_tests/test_contracts.py`

RUL 어댑터 반환 스키마는 `cellguard.rul.v2`이다. `compatible_with_gpr_response`는 false다. 구간 키는 `interval_95_conformal`이고 `gpr_std`는 null이다. 기존 `interval_95`에 conformal 경계를 넣어 기존 클라이언트가 표준편차 구간으로 읽게 하지 않는다.

분류 스키마는 `cellguard.classifier.pack44`이고 `compatible_with_edge_mlp`는 false다. 복합 라벨은 추가하지 않는다.

잔차 어댑터는 4개 셀 전압과 잔차를 낸다. 채택 탐지기 이름은 `persistence_residual_plus_temperature_rise`로 남겨 둔다.

합성 입력 테스트 14개가 통과했다. 그 통과는 실측 MAE나 F1이 아니다. 운영 서버, Raspberry Pi, Arduino, MQTT에는 명령을 보내지 않았다.
