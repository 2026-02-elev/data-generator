# 실험 완성도

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

등록 232건. 상태 {'COMPLETED': 225, 'BLOCKED': 7}. 프로세스 벽시계는 1차 40.9분, 추가 실험 9.3분, 누락분 재실행 5.9분으로 합계 약 56.1분이다.
디스크 여유 634.1 GB에서 634.1 GB.
필수 토큰 중 레지스트리에 없는 항목: 없음.
이름에 토큰이 있다는 사실만 확인한다. BLOCKED와 FAILED는 완료가 아니다.

## 완료가 아닌 항목

| 실험 | 상태 | 원인 |
|---|---:|---:|
| team_saved_classifier | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_residual | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_load_esr | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_edge_replay | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_multilabel | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_full_17d_retrain | BLOCKED | 전류 측정과 저장된 잔차 계수가 없어 팀 17차원 벡터를 만들 수 없다. 0으로 채우지 않았다. |
| imbalance_smote | BLOCKED | imblearn이 설치되어 있지 않다. 실측 행을 복제한 random oversample과 잡음 증강만 실행했다. |
