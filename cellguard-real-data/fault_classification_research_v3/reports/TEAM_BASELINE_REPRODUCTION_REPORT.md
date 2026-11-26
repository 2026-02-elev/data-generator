# 팀 기준 재현

정답은 명령으로 주입한 고장 조합이다. 자연 발생 고장을 독립 검증한 결과가 아니다. 채택은 보류다.

팀 문서의 단일 71/80, 복합 exact match 0.800과 8-class macro F1 0.739, 정상 오경보 0/27은 참고 수치다. 저장 가중치가 없어 같은 replay로 재현하지 않았고 개선율을 계산하지 않는다.

| 실험 | 상태 | 원인 |
|---|---:|---:|
| team_saved_classifier | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_residual | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_load_esr | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_edge_replay | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_saved_multilabel | BLOCKED | 로컬 mlops_backend, ML_model, data-generator에서 분류기 layers, 잔차 coef, 부하 ESR 임계값 파일을 찾지 못했다. 테스트용 더미 가중치는 팀 저장 모델이 아니다. |
| team_full_17d_retrain | BLOCKED | 전류 측정과 저장된 잔차 계수가 없어 팀 17차원 벡터를 만들 수 없다. 0으로 채우지 않았다. |

TEAM_ARCHITECTURE_RETRAINED_PARTIAL_SENSOR는 전류와 잔차 계수가 빠진 센서 부분 특징으로 다시 학습한 참조망이다. 팀 저장 모델이 아니다.
