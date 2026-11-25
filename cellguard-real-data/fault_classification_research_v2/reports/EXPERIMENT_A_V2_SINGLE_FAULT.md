# 실험 A

단일 고장 에피소드만 썼다. 창은 validation에서 고른 20초, 집계는 3연속이다. Train 창은 에피소드당 최대 12개로 줄여 긴 에피소드가 학습을 독점하지 않게 했다.

Validation macro F1은 Logistic 0.164, Extra Trees 0.347, HistGradientBoosting 0.364, LightGBM 0.307이다. 1위는 HistGradientBoosting이다. NONE 오경보는 네 모델 모두 19로, validation 정상 에피소드 전부다.

Test는 80개 중 창이 있는 73개다. 정확도 0.384, macro F1 0.338, NONE 오경보 26/26이다. 클래스별로는 NONE 0/26, ESR 4/13, LEAK 14/19, HEAT 10/15다. 지원 수가 16, 22, 15, 27과 다른 것은 창이 없는 에피소드를 분모에서 뺐기 때문이다.

정상 오경보가 모든 정상 에피소드에서 났으므로 이 모델을 채택하지 않는다. V1 Logistic의 test macro F1 0.251, 오경보 16/27과 관측이 다르고, 오경보가 더 나쁘다.

정답은 명령 주입이다.
