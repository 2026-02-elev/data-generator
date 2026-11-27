# CellGuard classification V4

팀 `origin/main` `63447e4c5d98631c6a6e166fef872357da973929`의 엣지 재생을 고정하고 분류기만 교체한 마지막 통제 실험이다.

원본 저장 가중치는 없다. 잔차, 부하 ESR, 팀 MLP는 같은 코드로 다시 맞춘 RECONSTRUCTED_BASELINE이다. 라벨은 명령으로 주입한 고장 조합이며 자연 발생 고장을 독립적으로 검증한 것이 아니다.

데이터 zip은 저장소에 넣지 않는다. 실행에는 `CELLGUARD_FAULT_ZIP`과 `MLOPS_PINNED_ROOT`가 필요하다. 핀한 팀 소스는 이 저장소에 복사하지 않는다.

단일 라벨 추천: `A0` (NO_IMPROVEMENT).
다중 라벨 추천: `B0` (TRADE_OFF).

보고서는 `reports/`에 있다.
