# 제출 체크리스트

대상 저장소는 https://github.com/2026-02-elev/ML_model 이다. 이번 작업은 push, main 병합, 운영 모델 교체를 하지 않는다.

| 항목 | 상태 |
|---|---|
| V2 커밋 `7d5317f` 유지 | 유지함. 새 브랜치는 `cursor/cellguard-final-validation` |
| 원본 `cycles.csv`, raw.rar, XLS 233개 미포함 | 미포함 |
| 대용량 중간 산출물 미포함 | 창 캐시와 `cgt_eligible.csv`는 패키지에 없음 |
| 모델 파일 중복 복사 | 하지 않음. manifest에 SHA-256과 기존 상대 경로만 기록 |
| 비공개 MLOps 소스 복사 | 하지 않음 |
| 개인 OneDrive 경로 | 제출 README에 넣지 않음. V2 설정 파일에는 로컬 경로가 있으므로 그 파일을 공개 패키지에 넣지 않음 |
| 인증키 | 패키지에서 발견되지 않음 |
| Ren 출처 | figshare SCs, DOI 10.6084/m9.figshare.11522082, CC BY 4.0. CSV는 포함하지 않음 |
| 재현 명령이 실제 파일과 일치 | `final_validation` README와 패키지 README에 있는 pytest, `run_checks.py`, 합성 추론만 실행 대상으로 적음 |
| 예측구간 상수 | 포함. 교차검증 포함률과 다른 값임을 파일에 명시 |
| 디스크 | 작업 전후 여유 약 86.7%. raw.rar를 열지 않음 |

공개 push 전에 필요한 사용자 확인:

1. 이 브랜치의 로컬 커밋을 원격에 올릴지
2. 모델 joblib과 npz를 GitHub 파일 크기 제한 안에서 올릴지, manifest만 올릴지
3. MLOps 저장소의 문장 인용 범위를 팀이 허용하는지
