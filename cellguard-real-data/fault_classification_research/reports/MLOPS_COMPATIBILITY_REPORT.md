# MLOps 호환

`origin/main` `a52040d`의 분류 API는 셀마다 softmax 클래스 또는 sigmoid 고장 목록을 반환한다. 키는 `probs`, `label`, `labels`, `classifier_type`, `probs_layout`이다. 단일 라벨은 임계값이 없고, 멀티라벨은 `esr`, `leak`, `heat` 순서의 sigmoid다.

이번 선정 모델은 팩 단위다. 실험 A는 NONE, ESR, LEAK, HEAT 중 하나다. 실험 B는 ESR, HEAT, LEAK 세 비트와 그 조합이다. 비트 순서는 팀의 `esr`, `leak`, `heat`와 다르다.

팩 조합을 특정 셀의 고장 목록으로 나눠 넣지 않는다. 셀 위치를 예측하지 않았기 때문이다. 기존 반환 타입의 의미를 바꾸지 않았고 `mlops_backend`도 수정하지 않았다.

호환 판정은 INCOMPATIBLE이다. 운영에 넣지 않는 어댑터라면 새 버전 필드에 팩 조합과 비트 순서를 두고, 기존 `labels`는 비워 두는 방식이 맞다. 그 어댑터를 이 저장소 밖에 배포하지 않았다.

모델 파일은 새 Python 프로세스에서 다시 열렸다. 실험 A는 `LogisticRegression`, 실험 B는 `MultiOutputClassifier`다. 전처리 scaler도 따로 저장되어 있다. manifest의 데이터 SHA-256은 `bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073`이다.
