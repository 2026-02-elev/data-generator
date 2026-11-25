# 잔차 모델 고도화

정상 다음 시점 전압만 학습했다. Ridge alpha 0.1은 앞 실험에서 검증으로 고른 값이라 다시 탐색하지 않았다. 검증 MAE는 persistence 0.005098 V, ridge 0.003659 V로 앞 실험과 같은 자리다. HistGradientBoosting은 0.004090 V로 ridge보다 나쁘다. Torch MLP는 0.4565 V로 쓰이지 못한다.

이번 탐지기는 잔차 절댓값의 셀 최대에 EWMA 0.2를 걸고, 검증 정상 점수의 0.999 분위수를 임계값으로 썼다. 온도 상승 채널은 넣지 않았다. 검증과 테스트에서 ESR, LEAK, HEAT onset이 모두 0이다. 앞 실험의 persistence와 온도 상승 탐지기가 테스트 HEAT 9/17을 낸 것과 다르며, 그 탐지기를 대체하지 않는다.

검증 MAE가 가장 낮은 모델은 ridge다. 탐지 onset이 모두 0이라 MAE가 낮은 모델을 탐지 개선으로 채택하지 않는다. 새 잔차 모델을 채택하지 않는다.

Random Forest, Extra Trees, LightGBM, XGBoost, Residual MLP, GRU, TCN은 이번 실행에서 학습하지 않았다. LightGBM과 XGBoost는 설치되어 있지 않다. 셀별 오차 표와 탐지 지연은 저장하지 않았다. onset이 0이라 지연을 계산할 탐지 시각이 없다. 검증 LEAK 이벤트는 0개라 검증 LEAK 재현율은 비어 있다.

| 모델 | 검증 MAE (V) | 검증 HEAT onset | 테스트 HEAT onset |
|---|---:|---:|---:|
| persistence | 0.005098 | 0.0 | 0.0 |
| ridge | 0.003659 | 0.0 | 0.0 |
| hist_gradient_boosting | 0.004090 | 0.0 | 0.0 |
| torch_mlp | 0.456521 | 0.0 | 0.0 |

테스트 탐지 숫자는 선택에 쓰지 않았다. 모든 모델이 0이라 순서를 바꾸지도 않는다.
