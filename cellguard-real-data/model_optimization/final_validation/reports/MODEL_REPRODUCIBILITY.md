# 모델 재현성

Python은 3.12.10이다. 검증에 사용한 라이브러리는 numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, pytest 9.1.1이다. 분류와 RUL 추론에는 torch가 필요 없다.

## RUL

파일: `performance_advanced_v2/models/rul/extra_trees_full_data.joblib`

- SHA-256: `6ae37035609e511e10035027418c84873de8c33c8c6bf74b03a6d4326dd1e769`
- 크기: 17,699,521 bytes
- 클래스: `ExtraTreesRegressor`
- 트리 160, 깊이 16, `min_samples_split` 2, `min_samples_leaf` 2, `max_features` 1.0, `bootstrap` false, `criterion` squared_error
- 미도달 가중치 0.25
- 입력 14개, 순서는 `src/features.py`의 `FEATURE_NAMES`와 같다
- 스케일러는 `scaler_mean`, `scaler_scale` 배열이다. sklearn `StandardScaler` 객체는 들어 있지 않다
- 파일 안에 conformal 분위수는 없다

이 파일은 전체 데이터 재학습 결과다. 셀 MAE 448.1은 이 파일의 학습 오차가 아니라 외부 교차검증 점수다. 같은 숫자를 이 파일의 적합 오차로 붙이지 않는다.

새 프로세스의 pytest가 파일을 읽고, 같은 합성 이력에 같은 값을 내고, 예측을 0 이상으로 자르고, 하한 ≤ 점 추정 ≤ 상한을 확인했다. 13점 미만, 순서가 뒤집힌 사이클, NaN은 거부한다. 확장 기울기는 창 안 점이 3개 미만이면 0이다.

구간 파일 `models/rul/conformal_deployment.json`의 절대 잔차 분위수는 1713.7902799805618이다. 셀 90개로 맞추고 셀 23개로 보정했다. 교차검증 구간이 아니므로 포함률 95.2%를 이 상수에 부여하지 않는다.

## 분류기

파일: `model_optimization/models/fitted/hgb_logistic_average/model.joblib`

- SHA-256: `45cda2d292127a6307ec9c10de00d57b0470895c2eaa6a0cd59018ccc43138d6`
- dict 키: `classes`, `kind`, `leak_threshold`, `model`
- `model` 키: `hgb`, `logistic`
- 특징 44개. 순서와 중앙값, 평균, 표준편차는 같은 디렉터리의 `manifest.json`

pytest가 44차원 입력을 읽고 확률 합이 1인 4개 클래스를 확인했다. 17차원과 Inf는 거부한다. 이 테스트는 인터페이스 확인이며 실측 F1이 아니다.

## Ridge

파일: `results/phase6/model_package/ridge_numpy.npz`

- SHA-256: `115bcb1a80ae8e8059d6aca4c9a54a7949ee006cb5a99e0b0e7f3095906b04fd`
- 키: `coef`, `intercept`, `mean`, `std`, `median`

pytest가 14개 입력에서 4개 셀 전압을 내고, 관측에서 예측을 뺀 잔차를 확인했다. 13개 입력은 거부한다. EWMA는 같은 run의 연속 표본에서만 갱신되고, 10초 간격이나 다른 run에서는 초기화된다.

## 테스트

명령:

```text
d:\data-generator\.venv\Scripts\python.exe -m pytest cellguard-real-data\model_optimization\final_validation\tests cellguard-real-data\model_optimization\final_validation\integration\compatibility_tests -q
```

결과: 14 passed.
