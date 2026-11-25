# PyTorch 구조

P0로 삼으려던 팀 네트워크는 셀별 17차원, hidden 32, 단일 라벨 softmax 또는 멀티라벨 3출력이다. 가중치가 없고 이 데이터의 팩 전류와 잔차 계수도 없어 그 네트워크를 저장된 모델로 평가하지 못했다. 상태 BLOCKED.

이 연구에서 학습한 네트워크는 32차원 prefix-20 벡터 또는 `(20, 8)` 실측 시계열이다. 구조는 MLP, Deep MLP, Residual MLP, LayerNorm MLP, feature attention, focal MLP, 1D-CNN, causal padding TCN, GRU, LSTM이다. 옵티마이저는 AdamW, 학습률 0.001, weight decay 0.0001, gradient clip 1, 최대 25 full-batch epoch, validation macro F1 patience 6이다. 멀티라벨 손실은 BCEWithLogits이고 학습 중 sigmoid를 겹치지 않았다. Focal은 gamma 2다.

에폭별 loss 파일은 남기지 않았다. 그래서 학습 곡선 그림은 만들지 않았다.

단일 고장 validation에서 가장 높은 PyTorch 모델은 focal MLP 0.3012다. Logistic 0.3429보다 낮다. 8클래스에서 가장 높은 PyTorch 멀티클래스는 Residual MLP 0.1247, 멀티라벨 PyTorch는 LayerNorm MLP 0.1275다. 둘 다 멀티라벨 XGBoost 0.2162보다 낮다. 시계열 모델은 정적 벡터를 늘려 넣은 것이 아니지만, 처음 20개 active 샘플만으로는 트리와 선형 모델을 넘지 못했다.

에피소드가 772개라 hidden 32와 16을 넘기지 않았다. 더 큰 망을 시험하지 않은 이유는 표본 수와 순차 학습 제한이다.
