# 전압 예측과 고장 분류 검증

## Ridge

채택 계수는 `results/phase6/model_package/ridge_numpy.npz`이다. SHA-256은 `115bcb1a80ae8e8059d6aca4c9a54a7949ee006cb5a99e0b0e7f3095906b04fd`이다. `coef`는 (4, 14), `intercept`는 (4,), `mean`, `std`, `median`은 각 14개다.

입력 순서는 `v1 v2 v3 v4 t1 t2 t3 t4 spread dv1 dv2 dv3 dv4 dt_prev`이다. 출력 순서는 `cell_1`부터 `cell_4`의 다음 전압이다. 학습은 학습 분할의 정상 행만 사용한다. 목표값은 볼트이고, 예측 뒤에 다른 단위로 되돌리는 변환은 없다.

검증 MAE 0.0036587928360879915 V는 V2 `selection.json`의 교체 기준과 같다. 지속 예측의 검증 MAE는 0.005098435068303566 V이다. 이 MAE는 전압 오차다. 고장 onset이 아니다.

채택 탐지기는 지속 잔차와 온도 상승이다. α=0.2, `temp_mode=rise`, 분위수 0.999, 전압 임계값 0.025206015466180683 V, 온도 임계값 0.7이다. 공식 검증 HEAT onset 0.6, ESR onset 0.18181818181818182, 정상 onset 2, LEAK는 사건이 없어 null이다. 파이프라인 간격 상한은 2.5초, grace는 20초, 온도 기준 시상수는 300초다.

V1에서 온도 채널을 뺀 EWMA는 ESR, LEAK, HEAT onset이 모두 0이었다. 그 탐지기는 채택하지 않는다. V2에서 Ridge와 지속 예측의 HEAT, ESR onset은 같았고, 온도 채널이 그 재현율을 좌우한다. 전압 모델이 좋아져도 그 탐지 재현율이 따라 오르지 않았다.

어댑터의 EWMA는 간격이 2.5초를 넘거나 run이 바뀌면 상태를 초기화한다. 이 상태는 채택 탐지기를 대체하지 않는다.

## 분류기

저장 파일은 `model_optimization/models/fitted/hgb_logistic_average/model.joblib`이다. SHA-256은 `45cda2d292127a6307ec9c10de00d57b0470895c2eaa6a0cd59018ccc43138d6`이다. 내용은 HGB와 logistic이다. HGB는 `HistGradientBoostingClassifier`, logistic은 `LogisticRegression`이다. 입력은 44개다.

확률은 두 모델의 `predict_proba`를 클래스 순서에 맞춘 뒤 0.5씩 평균한다. 라벨은 평균 확률의 argmax다. 저장 모델의 `classes_`는 `ESR, HEAT, LEAK, NORMAL`이다. 반환 순서는 `NORMAL, ESR, LEAK, HEAT`로 정렬한다. 별도의 확률 보정이나 클래스별 임계값은 이 평균 모델에 없다.

내부 홀드아웃 Macro F1 0.8461337656154174는 `experiment_a/development.json`과 `selection.json`의 `macro_f1`이다. 정상 오경보율 0.013759328358208955는 같은 행의 `normal_predicted_fault_rate`이며, 코드에서 공식 검증 값으로 덮어쓴 값이다. 공식 검증 Macro F1은 0.44492236098396565이다. 공식 검증에 LEAK가 없어서 내부 F1과 다르다. 테스트 Macro F1 0.8181957937561286은 선택 이후 한 번 기록된 값이며 V2는 테스트를 다시 채점하지 않았다.

내부 onset은 LEAK 1.0, ESR 0.9166666666666666, HEAT 0.8181818181818182이다. V2가 다시 학습한 평균의 내부 F1은 0.831970624063011이다. 저장 파일의 0.8461337656154174보다 낮아 교체하지 않았다.

부하 측정 ESR 탐지기는 별도다. 파라미터는 `github_release/models/load_esr/parameters.json`의 임계값 3.4429849433264446이다. 이 분류기가 그 탐지기를 덮어쓰지 않는다.

## 복합 고장

이 모델은 단일 라벨 다중 클래스다. 한 창에 NORMAL, ESR, LEAK, HEAT 중 하나만 낸다. 복합 고장 다중 라벨 모델이 아니다. 이번 검증은 API 출력 형식을 복합 고장용으로 바꾸지 않는다.
