관측이 다르므로 한 표의 숫자로 개선율을 계산하지 않는다.

| 모델 | 관측 | accuracy | macro F1 | 정상 오경보 |
|---|---:|---:|---:|---:|
| 팀 문서 참고 | 참고 | 71/80 | — | — |
| V1 Logistic | prefix 20 | 0.275 | 0.251 | 16/27 |
| V2 HistGradientBoosting | 20초, 73/80 | 0.384 | 0.338 | 26/26 |

| 모델 | 관측 | exact match | 8-class macro F1 | 정상 오경보 |
|---|---:|---:|---:|---:|
| 팀 문서 참고 | 참고 | 0.800 | 0.739 | 0/27 |
| V1 Multi-label XGBoost | prefix 20 | 0.130 | 0.090 | 20/27 |
| V2 Multi-class LightGBM | 20초, 106/115 | 0.217 | 0.187 | 26/26 |
| V2 Multi-label LightGBM | 20초, 106/115 | 0.415 | 0.425 | 19/26 |
