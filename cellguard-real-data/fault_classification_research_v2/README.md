# 인과 이동 윈도우 고장 분류 V2

V1 커밋 `544b6b1`의 다음 연구다. V1 디렉터리는 바꾸지 않는다. 정답은 명령으로 주입한 고장이다.

팀 저장 가중치와 잔차 계수는 `mlops_backend` `origin/main` `3ab8b19`에 없다. 분류기 소스는 `a52040d`와 같다. 재현 상태는 PARTIAL이다.

## 실행

이 폴더에서 기존 `.venv`로 실행한다.

```text
python src/run_v2.py --data <cellguard-fault-final.zip>
python -m pytest tests
```

ZIP은 스트리밍만 하고 커밋하지 않는다. 기대 SHA-256은 `bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073`이다.

## 결과

20초 창이 validation에서 10, 30, 60초보다 높았다. 복합 고장 validation 1위는 LightGBM, test 8-class macro F1 0.187, exact match 0.217, 정상 오경보 26/26이다. 단일 고장은 HistGradientBoosting, macro F1 0.338, 오경보 26/26이다. 점수는 창이 만들어진 106개와 73개 기준이다.

정상 오경보가 모든 정상 에피소드에서 나서 채택을 보류했다. 부하 펄스는 UTC가 없고 nano_ms 전역 변환이 맞지 않아 넣지 않았다.

표는 `reports/FINAL_V2_COMPARISON_REPORT.md`에 있다.
