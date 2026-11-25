# MLOps 호환

팀 API는 셀별 `probs`, `label`, `labels`, `classifier_type`, `probs_layout`이다. 멀티라벨 순서는 `esr`, `leak`, `heat`다. 이 연구의 비트 순서는 ESR, HEAT, LEAK다.

이번 출력은 에피소드 조합 하나다. 셀에 나누어 넣지 않는다. `mlops_backend`는 수정하지 않았다. 드롭인 교체는 불가능하다. 통합하려면 버전이 다른 팩 단위 필드가 필요하고, 기존 `labels`는 비워야 한다.

채택을 보류했으므로 운영 교체 대상도 아니다.

정답은 명령 주입이다.
