# 단일 고장과 복합 고장 분류

새 실측 ZIP으로 두 가지 분류만 비교했다. 실험 A는 NONE, ESR, LEAK, HEAT다. 실험 B는 여덟 가지 고장 조합 하나다. 정상 전압 모델, 잔차 탐지기, 부하 ESR 판정기, 수명 예측, 셀 위치 모델은 다시 학습하지 않았다.

정답은 명령으로 주입한 고장이다. 자연 고장의 독립 검증이 아니다.

## 데이터

공식 `label.split`만 사용한다. Train 541, validation 116, test 115. 단일 고장은 331 / 72 / 80이다. ZIP은 풀지 않고 스트리밍한다. 경로와 압축 파일은 커밋하지 않는다.

모델은 baseline과 active 처음 20샘플만 본다. 주입 구간 길이는 클래스마다 달라 길이 자체가 validation macro F1 0.497의 정보를 가진다. 그 길이가 끝나는 시점의 점수는 최종 모델이 아니다.

부하 펄스 시각이 null이고, 펄스는 ESR이 포함된 클래스에만 있다. 펄스 유무와 개수는 입력에서 뺐다. 명령, 라벨, 에피소드 id, 절대 시각, 고장 위상 문자열, 팩 전류도 넣지 않는다.

## 실행

저장소의 기존 `.venv`를 사용한다. 작업 디렉터리는 이 폴더다.

```text
python src/run_experiments.py --data <cellguard-fault-final.zip>
python src/make_figures.py
python -m pytest tests
```

선정은 validation macro F1이다. Test는 그 다음 한 번만 계산한다.

## 결과

실험 A 선정 모델은 Logistic Regression이다. Test 정확도 0.275, macro F1 0.251, NONE 오경보 16/27.

실험 B 선정 모델은 멀티라벨 XGBoost이고 임계값은 ESR 0.4, HEAT 0.6, LEAK 0.7이다. Test exact match 0.130, 8-class macro F1 0.090, NONE 오경보 20/27, ESR+LEAK 1/11.

팀 `origin/main` `a52040d`의 저장 가중치가 없어 edge replay는 BLOCKED다. 2026-11-23 문서의 80%와 macro F1 0.739는 다른 관측의 참고값이다. 개선율로 쓰지 않는다.

모델 파일은 `models/experiment_a/best_model`과 `models/experiment_b/best_model`이다. 팩 단위 출력이라 기존 셀 단위 API에 그대로 넣을 수 없다.

자세한 표는 `reports/FINAL_COMPARISON_REPORT.md`에 있다.
