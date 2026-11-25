# CellGuard 제출 후보

CellGuard는 4개 슈퍼커패시터 셀의 전압, 온도, 사이클 이력으로 정상 전압, 고장 종류, 잔여 수명을 추정한다. 이 디렉터리는 커밋 `7d5317f`에서 채택한 모델을 재현하기 위한 검증 패키지다. 새 탐색 결과가 아니다.

## 모델 역할

- ② Ridge는 14개 입력으로 다음 셀 전압 4개를 예측한다.
- ③ HGB와 logistic의 확률 평균은 44개 팩 창 특징을 NORMAL, ESR, LEAK, HEAT 중 하나로 분류한다.
- ⑤ Extra Trees는 Ren 사이클 이력의 14개 특징으로 잔여 사이클과 conformal 구간을 낸다.
- 채택 이상 탐지기는 지속 잔차와 온도 상승이다. 부하 측정 ESR 탐지기는 별도다.

## 채택 모델

설정은 `configs/adopted.json`에 있다. 파일 위치와 SHA-256은 `manifests/models.json`에 있다. 큰 모델 파일은 용량을 줄이기 위해 여기로 복사하지 않았다.

## 기존 모델 대비 차이

같은 RUL 외부 평가에서 기준선 셀 MAE 545.019500073745, 배치 MAE 701.7949962525065는 Extra Trees V2에서 448.06098596459026, 649.3284176631701이다. 포함률은 0.9344703770197487에서 0.952423698384201, 평균 너비는 3640.01968981675에서 3346.731030487106이다. 조기 EOL 오판률은 둘 다 0.027777777777777776이다.

GPR 650.1과 V1 Extra Trees 591.4827992416675는 평가 조건이 달라 개선율로 계산하지 않는다. 표와 제한은 `reports/RUL_FINAL_VALIDATION.md`에 있다.

## 데이터 구분

실측 run은 전압과 온도 분류, 잔차에 쓴다. Ren 데이터는 figshare SCs, DOI 10.6084/m9.figshare.11522082, CC BY 4.0이다. CSV는 이 패키지에 없다. Ren 잔여 수명은 실측 장치 수명이 아니다.

## 설치

Python 3.12.10과 `requirements.txt`의 numpy 2.5.3, scikit-learn 1.9.1, joblib 1.6.0, pytest 9.1.1이면 추론과 특징 테스트가 동작한다. torch, xgboost, lightgbm, catboost는 이미 끝난 V2 학습에만 필요했다.

## 추론

작업 디렉터리는 `d:\data-generator`이다. 모델 파일이 manifest의 경로에 있어야 한다.

```text
d:\data-generator\.venv\Scripts\python.exe cellguard-real-data\model_optimization\final_validation\release_candidate\examples\predict_synthetic.py
```

출력은 합성 입력의 인터페이스 확인이다.

## 학습

학습 스크립트는 `src/training/README.md`에 적은 기존 V2 파일이다. 이 패키지에서 다시 학습하지 않는다.

## 평가 재현

```text
d:\data-generator\.venv\Scripts\python.exe cellguard-real-data\model_optimization\final_validation\src\run_checks.py
```

## 예측구간

`models/rul/conformal_deployment.json`의 절대 잔차 분위수를 점 추정에 더하고 빼서 하한을 0 이상으로 자른다. 반환 키는 `interval_95_conformal`이다. GPR 표준편차는 만들지 않으며 `gpr_std`는 null이다. 이 상수는 교차검증 포함률 95.2%가 아니다.

## MLOps 통합

기존 MLOps 코드는 포함하지 않았고 수정하지 않는다. 통합 분석은 `reports/MLOPS_COMPATIBILITY_REPORT.md`에 있다. 무수정 교체는 불가이고, 비운영 어댑터는 상위 `final_validation/integration`에 있다.

## 사용 제한

전체 데이터 모델에 교차검증 MAE를 붙이지 않는다. 분류기는 복합 고장을 한 번에 내지 않는다. Ridge MAE는 탐지 성능이 아니다. 3000사이클 이상 RUL 구간의 포함률은 0.8845070422535212로 95%보다 낮다.

## 데이터 누출 방지

셀 단위 외부 fold, 배치 홀드아웃, 학습 fold 안에서만 맞춘 스케일러, 과거 이력만 사용하는 특징을 유지한다. EOL 라벨의 중심 이동 평균은 입력 특징이 아니다. 자세한 검사는 `reports/RUL_FINAL_VALIDATION.md`에 있다.

## 저장장치

원본 압축 파일과 XLS, 사이클 CSV, 대용량 캐시는 넣지 않는다. 기존 실험 결과를 덮어쓰지 않는다. 디스크 복구 명령은 사용자 승인 없이 실행하지 않는다.

## 테스트

```text
d:\data-generator\.venv\Scripts\python.exe -m pytest cellguard-real-data\model_optimization\final_validation\release_candidate\tests -q
```
