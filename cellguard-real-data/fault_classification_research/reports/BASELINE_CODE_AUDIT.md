# 기준 코드 감사

기준 커밋은 `mlops_backend`의 `origin/main` `a52040d91459d2b6c0ad711b88b811ad7e9b5674`이다. 작업 트리는 `feature/multiclass`라서 바꾸지 않았고, `git show origin/main`으로만 읽었다. `mlops_backend` 파일은 수정하지 않았다.

## 최신 분류기 계약

`app/edge_ref/classifier.py`의 입력은 셀마다 17개다.

`z_mean`, `z_std`, `z_min`, `z_max`, `rest_slope_mv_s`, `has_rest`, `load_offset_mv`, `has_load`, `max_jump_mv`, `temp_dev_c`, `temp_valid`, `temp_rise_c`, `frac_charge`, `frac_discharge`, `v_mean`, `abs_current_a`, `current_valid`.

정규화는 모델에 저장된 `norm_mean`, `norm_std`다. 네트워크는 `app/pipelines/classifier.py`에서 17 → 32 ReLU → 출력이다. `HIDDEN = 32`.

단일 라벨은 softmax와 argmax다. 임계값이 있으면 설정 오류다. 클래스에는 normal이 포함된다.

멀티라벨 클래스는 `esr`, `leak`, `heat` 순서다. 이 연구의 비트 순서는 ESR, HEAT, LEAK라서 순서가 다르다. 출력은 sigmoid이고 학습 손실은 BCEWithLogits다. 추론에서 sigmoid를 한 번 더 적용하지 않는다. 임계값이 없으면 0.5로 채우지 않고 오류로 둔다.

`scripts/train_faults.py`의 창은 `window_s` 20, `stride_s` 1, `min_since_onset_s` 5다. `classifier.py` 기본 `WINDOW_S`는 60이다. 학습 스크립트와 모듈 기본값이 다르다. 2026-11-23 운영 재현의 창은 학습 스크립트의 20초다.

에피소드 집계는 잔차 3연속, 분류기 임계값 3연속, 부하 ESR 단발, 같은 셀 60초 억제다. 누설·과열은 분류기에서만 나온다. 2026-11-23 문서의 멀티라벨 임계값은 validation 에피소드 macro F1로 고른 leak 0.9, heat 0.85다. 부하 임계값과 잔차 임계값도 그 보고서에서 이 장치 기준으로 다시 맞춰져 있다.

## 가중치

`origin/main`에 분류기 가중치, 잔차 계수, 부하 ESR 계수 파일이 없다. 저장된 팀 모델을 새 데이터에 그대로 돌리는 평가는 BLOCKED다. 재학습한 모델을 그 저장 모델이라고 적지 않았다.

2026-11-23 문서의 test 정확도 80.0%, macro F1 0.739, ESR 38/43, LEAK 38/51, HEAT 38/39, ESR+LEAK 3/11, 정상 오경보 0/27, 전체 오경보 12는 잔차와 부하 ESR이 결합된 edge replay 수치다. 이 연구에서 다시 계산하지 않았다.

## 이전 저장 모델

`hgb_logistic_average` 저장본은 44개 창 특징과 NORMAL/ESR/LEAK/HEAT 단일 라벨이다. 잔차는 Ridge가 아니라 지속 전압 변화다. 이번 32차원 에피소드 벡터와 계약이 다르다. 가중치 그대로 평가는 INCOMPATIBLE이다. 같은 331개 단일 고장 에피소드로 다시 학습한 비교는 실험 A에 있다.

이 데이터에는 팩 전류가 없다. 팀 특징의 `abs_current_a`를 0으로 채워 팀 모델처럼 보이게 만들지 않았다.
