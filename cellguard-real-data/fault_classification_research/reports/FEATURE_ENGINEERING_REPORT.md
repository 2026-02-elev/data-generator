# 특징

두 실험은 같은 `src/common/features.py`를 쓴다. 셀 4개에 대해 다음 8개를 이 순서로 붙인다. 전부 32개다.

`dv`, `dv_rel`, `vslope`, `dt`, `dt_rel`, `tslope`, `sag`, `sag_rel`.

`dv`는 active 구간 최저 전압에서 baseline 평균을 뺀 값이다. `dt`는 품질이 VALID인 온도만 쓰고, 구간 최고값에서 baseline을 뺀다. VALID가 아니면 결측으로 두고 비유한 값은 0이다. 상대값은 그 셀에서 나머지 세 셀의 평균을 뺀 것이다. 기울기는 구간 안의 과거 점만 쓰는 선형 기울기다.

운영 후보는 `causal_prefix20`이다. baseline을 유지하고 active 샘플은 처음 20개에서 자른다. 그 뒤의 주입 구간, post, drain, rest는 보지 않는다. 시계열 모델도 같은 처음 20개 active 샘플을 `(20, 8)`로 넣는다. 고정 벡터를 시계열처럼 reshape하지 않았다. 짧은 구간은 뒤를 0으로 채운다.

## 왜 주입 종료 시점이 아닌가

Train active 길이는 클래스마다 다르다. 길이만으로 validation 8-class macro F1이 0.497이다. 주입이 끝나는 시점의 요약은 그 길이를 의사결정 시각에 싣는다. 그 조건의 모델은 `results_end_of_active_audit`에만 두었고, 최종 모델로 고르지 않았다. 그 조건의 단일 고장 Extra Trees test macro F1은 0.971, 복합 LightGBM test macro F1은 0.889였다. 이 숫자를 20샘플 모델이나 팀 edge replay에 대한 개선율로 쓰지 않는다.

## 부하 펄스

부호는 첫 펄스 전압에서 이후 펄스의 최저 전압을 뺀 값이다. 양수면 이후 부하 전압이 더 낮다. 예시 ESR 펄스는 511/520/436/486 mV에서 이후 436/385/386/419 mV로 내려가므로 이 부호는 물리 방향과 맞다. 전류가 없어 ESR 옴 값이라고 하지 않는다.

이 파일의 loaded_sample timestamp는 null이다. 시각을 증명할 수 없는 펄스는 인과 입력에 넣지 않았다. 그 결과 운영 모델의 sag 특징은 0이다. 펄스 개수도 넣지 않았다. Train에서 펄스가 있는 클래스는 ESR이 포함된 클래스뿐이기 때문이다.

금지 필드, 에피소드 id, split, 절대 시각, `stim_esr` 같은 위상 문자열은 입력이 아니다. 위상은 baseline, active, post, ignore로만 접었다. Scaler는 train만으로 맞춘다.

온도만, 전압만, 부하만에 대한 validation macro F1은 `results/experiment_b/feature_ablation.csv`에 있다. prefix-20에서는 전압 0.198, 온도 0.115, 부하 0.035, 전체 0.104다. 부하는 정보가 없고, 20샘플 안의 전압·온도만으로 8클래스가 분리되지 않는다.
