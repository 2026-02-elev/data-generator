<!-- Author: Yongho Ahn <nanhosoft@gmail.com> -->
# 실측 보정 계획 (calibration_plan)

목표: 하드웨어가 검증된 뒤 수집한 **실측 normalized_sample_v1 로그**로 생성기 파라미터를 교체한다.
원본 실측 로그는 수정하지 않으며, 보정 결과는 새 config 파라미터(`source_level: CALIBRATED` +
`calibration_run_id` + `calibration_data_sha256` + `calibration_report`)로만 반영한다.

> 전제: 아래 실험은 펌웨어 명세 §13의 Stage 0~3 게이트를 사람이 통과한 뒤, 감독 하에서만 수행한다.
> 이 문서는 실험 승인서가 아니다.

## 1. 현재 구현 상태 (`cg-sim calibrate`, STUB)

| 항목 | 상태 |
|---|---|
| 입력 | `observations.jsonl` 파일 또는 데이터셋 디렉터리, 입력 전체 SHA-256 기록 |
| 셀별 R2 방전 시정수 τ | **구현** — 휴지 구간(충방전/고장/히터 명령 없음, voltage_quality VALID, ≥120 s) 로그-선형 회귀 |
| 셀별 C (휴지) | **구현** — `C = τ / R2` (R2 = 1 kΩ 공칭 가정) |
| 셀별 C (충전) | **구현** — `C = ∫(I − v/R2)dt / Δv` (INA219 VALID 충전 구간 ≥10 s) |
| CALIBRATED 라벨 | 입력이 전부 `measured_*`일 때만. 합성 입력은 `MODEL_ASSUMPTION`으로 강등하고 거부 사유 기록 |
| ESR, PC817 누설, 열, ADC 이득/오프셋, INA219 부호/이득 | **미구현** (보고서 `not_estimated`) |

검증: 합성 N-01(1200 s)로 실행하면 τ ≈ 5000 s(±3% 이내, 테스트)이며 CALIBRATED가 거부된다.

## 2. 보정 대상과 실험 설계

| # | 파라미터 | 데이터/곡선 | 방법 | 식별 조건·주의 |
|---|---|---|---|---|
| 1 | 셀별 C_i | 정전류에 가까운 22 Ω 충전 구간, 휴지 방전 | `I ≈ C dv/dt + v/R2` 미분방정식 최소제곱 | INA219 필요. 휴지만 쓰면 C·R2 곱만 식별(R2 공차 별도 측정) |
| 2 | R2 유효값 / 추가 자가누설 | 장시간(≥1 τ) 휴지 | 다지수 적합으로 R2 외 누설 분리 | 온도 기록 필수, 수 시간 단위 |
| 3 | 셀 기본 ESR | 충전/방전 시작·정지 순간의 단자 전압 계단 | `ΔV_cell = ΔI · R_esr` (5 Hz 한계 → 계단 전후 외삽) | 탭 차분 잡음 5 mV/LSB 고려, 반복 평균 |
| 4 | 삽입 ESR(0.47 Ω) 유효 변화 | 방전 중 ESR ON/OFF | 같은 전류에서 해당 셀 단자 계단 | RLY1 접점 NO/NC 확정 후, 접촉저항 포함 |
| 5 | PC817 누설 g_opto / CTR | LEAK ON/OFF 휴지 기울기 비교 | `ΔI_extra = C·Δ(dv/dt)`, v 의존성으로 CTR 한계 추정 | 셀 전압 여러 수준에서 반복 |
| 6 | 열: C_th, R_th, η, 결합 k | 히터 PWM 계단 → NTC 응답 | 1차/결합 2차 모델 적합 | **NTC 포화 구간(≈25 °C 이하)은 식별 불가** — 개조 센서 또는 상온 > 26 °C 필요. 독립 과열 차단 필수 |
| 7 | NTC 지연·오프셋 | 히터 OFF 후 냉각 | τ_ntc, 오프셋 | 기준 온도계 병행 |
| 8 | ADC: AREF 실제값, 탭 이득/오프셋 | 정밀 전원으로 모의 탭 전압 주입(셀 미연결, Stage 1) | 채널별 선형 회귀 → CGK gain/offset | 멀티미터 기준값 기록 |
| 9 | ADC 잡음 | 고정 입력 장시간 RAW | 채널별 σ, 채널 간 상관 | |
| 10 | INA219 | 션트 실측, 설치 방향, 0 A 오프셋 | 기준 전류계 비교, 부호 결정 → `ina219_sign_correction` | 부호는 정규화 계층에서만 교정 |
| 11 | 시각 동기 | CGT millis vs Pi 수신 시각 | 오프셋/드리프트(ppm) 추정 | `nano_clock_ppm` |
| 12 | 스위칭 지연 | 명령 시각 vs 전류/전압 반응 시각 | requested→applied 지연 분포 | 5 Hz 해상도 한계, INA219 고속 폴링 권장 |

## 3. 절차

1. 실측 런마다 `firmware_version`, `hardware_revision`, `raw_log_ref`, 실험 ID를 기록(normalized 스키마가
   measured 소스에 대해 요구).
2. `cg-sim validate-dataset`와 같은 스키마 검사 통과 확인(합성과 실측이 같은 validator).
3. `cg-sim calibrate --input <measured logs> --out cal/<id>` → `calibration_report.json`
   (입력 해시, 방법, 결과, `parameter_overrides`).
4. override를 config에 반영(`{value, source_level: CALIBRATED, calibration_run_id, calibration_data_sha256,
   calibration_report}`) → 재생성 → 합성 vs 실측 곡선 비교(도메인 차이 그림) 보고.
5. 실측 최종 평가셋은 고정하고 보정·하이퍼파라미터 조정에 쓰지 않는다. 보고서에 `synthetic validation`,
   `measured validation`, `measured fault-injection test`를 분리 표기.
