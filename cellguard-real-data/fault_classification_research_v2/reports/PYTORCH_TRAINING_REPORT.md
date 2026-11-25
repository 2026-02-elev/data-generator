# PyTorch 학습

구조는 32 → 32 ReLU → 8이다. 팀 네트워크의 17입력을 재현한 것이 아니다. AdamW, 학습률 0.001, weight decay 0.0001, gradient clip 1, 배치 256, 최대 40 epoch, patience 8이다. 조기 종료는 window macro F1을 봤고 40 epoch를 모두 돌았다. 곡선은 `results/torch_curve.json`에 있다.

에피소드 macro F1은 0.182로 LightGBM 0.240보다 낮다. 시드 반복은 Extra Trees에만 했다. MLP를 더 키우거나 시계열 망을 추가하지 않은 이유는 20초 센서 특징에서 정상 오경보가 이미 전부이고, 모델 종류를 늘리기 전에 분리 가능성이 막혀 있기 때문이다.

정답은 명령 주입이다.
