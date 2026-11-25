# CellGuard 최종 검증

CellGuard는 4개 슈퍼커패시터 셀의 전압, 온도, 열화 이력으로 정상 전압, 고장 종류, 잔여 수명을 추정하는 모델 묶음이다. 이 디렉터리는 새 모델을 탐색하지 않고, 커밋 `7d5317f`의 채택 결과를 검증한다.

## 모델 역할

- ② Ridge는 다음 시점의 셀 전압 4개를 예측한다.
- ③ `hgb_logistic_average`는 30초 팩 창을 NORMAL, ESR, LEAK, HEAT 중 하나로 분류한다.
- ⑤ Extra Trees V2는 Ren 사이클 이력으로 잔여 사이클을 예측한다.
- 운영 탐지기는 Ridge가 아니라 지속 잔차와 온도 상승이다. 부하 측정 ESR 탐지기는 별도다.

## 채택 모델

- 전압: Ridge α=0.1
- 분류: HGB와 logistic 확률의 0.5 평균
- 잔여 수명: 특징 14개, 미도달 표본 가중치 0.25, Extra Trees 160그루, 깊이 16

## 기존 모델 대비 차이

같은 외부 평가에서 V2 기준선 셀 MAE 545.019500073745, 배치 MAE 701.7949962525065는 Extra Trees V2에서 448.06098596459026, 649.3284176631701이다. 95% 포함률은 0.9344703770197487에서 0.952423698384201이고 평균 너비는 3640.01968981675에서 3346.731030487106이다. 조기 EOL 오판률은 둘 다 0.027777777777777776이다.

GPR 셀 MAE 650.1과 V1 Extra Trees 591.4827992416675는 구간 정의와 학습 셀 수가 달라 이 차이의 개선율로 쓰지 않는다.

## 데이터 구분

실측 데이터는 장치에서 모은 전압·온도 run이다. Ren 데이터는 figshare SCs, DOI 10.6084/m9.figshare.11522082, CC BY 4.0의 사이클 표다. Ren 잔여 수명을 실측 장치 수명으로 보고하지 않는다. 미도달 셀의 외삽 EOL은 테스트 정답이 아니다.

## 설치

검증에 사용한 환경은 Python 3.12.10, numpy 2.5.3, scikit-learn 1.9.1, joblib 1.6.0, pytest 9.1.1이다. 저장소의 `.venv`를 사용한다.

## 추론

작업 디렉터리는 `d:\data-generator`이다.

```text
d:\data-generator\.venv\Scripts\python.exe cellguard-real-data\model_optimization\final_validation\examples\predict_synthetic.py
```

이 명령은 합성 이력으로 인터페이스만 확인한다. 출력은 실측 성능이 아니다.

## 학습

이 검증은 채택 모델을 다시 학습하지 않는다. V2 학습 진입점은 이미 있는 다음 파일이며, 다시 실행하면 전체 비교가 반복된다.

```text
cellguard-real-data\model_optimization\performance_advanced_v2\src\rul_v2.py
cellguard-real-data\model_optimization\performance_advanced_v2\src\fault_v2.py
cellguard-real-data\model_optimization\performance_advanced_v2\src\residual_v2.py
```

## 평가 재현

저장된 JSON과 보고서를 대조한다.

```text
d:\data-generator\.venv\Scripts\python.exe cellguard-real-data\model_optimization\final_validation\src\run_checks.py
```

이 명령은 이미 고른 Extra Trees 설정으로 배포용 구간 상수 하나를 다시 맞춘다. 탐색을 반복하지 않는다. 그 상수는 교차검증 포함률이 아니다.

## 예측구간

교차검증 구간은 fold마다 학습 셀의 20% 절대 잔차 95% 분위수다. 전체 데이터 joblib에는 그 분위수가 없다. 어댑터는 `models/rul/conformal_deployment.json`을 읽고 `interval_95_conformal`을 반환한다. `gpr_std`는 null이다.

## MLOps 통합

기존 서버 코드는 수정하지 않는다. 비운영 어댑터는 `integration` 아래에 있다. GPR 응답과 엣지 17차원 MLP와는 호환되지 않는다. 자세한 계약은 `reports/MLOPS_COMPATIBILITY_REPORT.md`에 있다.

## 사용 제한

- 전체 데이터 파일의 학습 오차를 교차검증 MAE로 말하지 않는다.
- 배포용 구간 상수에 포함률 95.2%를 붙이지 않는다.
- 분류기는 복합 고장을 동시에 내지 않는다.
- Ridge 전압 MAE를 고장 탐지 성능으로 말하지 않는다.
- PC에서 잰 시간을 Raspberry Pi 시간으로 말하지 않는다.

## 데이터 누출 방지

RUL 외부 fold는 셀 하나당 하나다. 배치 평가도 평가 배치를 학습에서 뺀다. 특징 선택과 하이퍼파라미터는 내부 시드 7만 사용한다. 스케일러는 학습 fold에서만 맞춘다. 입력 특징은 기준 시각 이전만 사용한다. EOL 라벨의 51점 중심 이동 평균은 라벨에만 쓰인다.

## 저장장치

`raw.rar`와 원본 XLS 233개는 열지 않는다. `cycles.csv`는 새로 복사하지 않는다. 기존 모델과 V1, V2 결과를 덮어쓰지 않는다. 대량 임시 파일과 병렬 대규모 학습을 만들지 않는다. 여유 공간이 20% 미만이거나 저장장치 오류가 나면 대량 작업을 멈춘다. 디스크 복구 명령은 사용자 승인 없이 실행하지 않는다.

## 테스트

```text
d:\data-generator\.venv\Scripts\python.exe -m pytest cellguard-real-data\model_optimization\final_validation\tests cellguard-real-data\model_optimization\final_validation\integration\compatibility_tests -q
```
