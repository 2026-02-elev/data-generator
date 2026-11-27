# 기준 시스템 감사

기준 저장소는 `origin/main` `63447e4c5d98631c6a6e166fef872357da973929`이다. `feature/multiclass`는 이 연구의 부모 브랜치이고, `feature/ai-models`는 이 실측 고장 분류 태스크가 아니다. 핀은 실험 전에 고정했다.

원본 저장 가중치는 핀한 트리에서 찾지 못했다. 파일 목록: `[]`입니다. 저장 가중치 평가는 **BLOCKED**다. 잔차, 부하 ESR, softmax MLP, 다중 라벨 MLP는 같은 학습 코드와 이 데이터로 다시 맞춘 **RECONSTRUCTED_BASELINE**이다. 재학습 모델을 원본 저장 모델이라고 부르지 않는다.

분류기 입력은 셀마다 17개다. 순서는 `z_mean`, `z_std`, `z_min`, `z_max`, `rest_slope_mv_s`, `has_rest`, `load_offset_mv`, `has_load`, `max_jump_mv`, `temp_dev_c`, `temp_valid`, `temp_rise_c`, `frac_charge`, `frac_discharge`, `v_mean`, `abs_current_a`, `current_valid`이다. 창은 20샘플, 이동은 1샘플, 최소 경과 5샘플이다. 전류가 없으면 `abs_current_a=0`, `current_valid=0`이다. z는 재학습한 잔차 계수로 계산했고 0으로 채우지 않았다.

엣지 재생은 잔차 3연속, 분류기 leak/heat만 3창 연속, 단일 라벨 확률 0.6, 부하 ESR 1회와 셀당 60초 억제를 그대로 쓴다. 에피소드 점수는 핀한 `edge_replay.summarize`다. 클래스 문자열은 정렬 규칙에 따라 `HEAT+LEAK`, `ESR+HEAT+LEAK`이다.

라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.

구성 파일 해시:

| file | sha256 |
| --- | --- |
| app/edge_ref/classifier.py | 4fd523080b2f6b4eb40cd3e606ece8a55235234b394d44f97c0b46554f8fe779 |
| app/edge_ref/residual.py | b3062ec18cf209f09e0756fe06bb8986a8bebab55aac9f34204d36c2f114d090 |
| app/edge_ref/load_check.py | 3c06ba7e240cd9ae7d61a02760ebe04f9e4b6be8fdb180be3866755c8696c020 |
| app/core/edge_replay.py | 49593c560352136cfcebb836d8d3ebd312b31556c21ee6853d18fdd0ecb97f4a |
| app/core/fault_dataset.py | a931daa33de2ffbac3cb30a26810710c2de69801f18cbec760c9943190ece8f5 |
| app/pipelines/classifier.py | d1d4dd1c59649ea091101406d4cede3b7ec1696c4bcedc1cb6c0645283197668 |
| app/pipelines/residual.py | 11cd0039668564c6c4c8c112c82bae33c436d869bbd92d02009cf0c3229e7764 |
| app/pipelines/load_esr.py | 7d521fb982dd3ef724d500b7044172f93abf9a26c239c40cef846289295ba3b7 |
