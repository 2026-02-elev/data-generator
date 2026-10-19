<!-- Author: Yongho Ahn <nanhosoft@gmail.com> -->
# 검증 보고서 (validation_report) — cg_sim 0.2.0

- 날짜: 2026-10-14 (펌웨어 리뷰 후 변경 반영: POWER 게이트⊃하네스 매핑, trip 13–15, NTC 이상 시작 거부, lockMask bit6), 환경: Python 3.13.16 / Linux x86_64, numpy 2.5.3, PyYAML 6.0.1, jsonschema 4.26.0,
  pytest 9.1.1, pyarrow 26.0.0 (선택).
- **모든 결과는 `synthetic validation`이다.** `measured validation`·`measured fault-injection test`는 수행되지
  않았다(실측 데이터 없음). 아래 수치는 모델이 자기 자신의 식과 일관됨을 보이는 것이지 실물 거동의 증거가 아니며,
  하드웨어 운용 승인이 아니다.

## 1. 재현 명령

```bash
pip install -r requirements-dev.txt          # 또는: pip install -e ".[dev,parquet]"
python -m pytest -q                           # 133 passed

# 데모(저장소의 demo_outputs/와 바이트 동일하게 재생성; manifest.operational 제외)
python -m cg_sim generate --config examples/small_demo.yaml --out demo_outputs/runs --emit-uart
python -m cg_sim validate-dataset --path demo_outputs/runs --report demo_outputs/validation_result.json
python -m cg_sim summarize --path demo_outputs/runs
python -m cg_sim report --path demo_outputs/runs --out demo_outputs/report --sensitivity
python -m cg_sim check-physics --sensitivity --json demo_outputs/check_physics.json

# 전체 시나리오 세트(N-01..L-01, 27 runs, 약 27 s)
python -m cg_sim generate --config examples/example_scenarios.yaml --out runs/full --emit-uart
python -m cg_sim validate-dataset --path runs/full
python -m cg_sim export --path runs/full --format parquet --split-by run_id
```

`cg-sim <command>`(설치형)과 `python -m cg_sim <command>`는 같은 `cg_sim.cli:main`이다.

## 2. 자동 시험 결과

`python -m pytest -q` → **133 passed** (약 20 s). 실패 0, skip 0(pyarrow 설치 환경; 미설치 시 Parquet 1건 skip).

| 파일 | 수 | 범위 |
|---|---:|---|
| test_physics.py | 14 | 1.25 F, τ_bleed 5000 s, 22 Ω 0.2273 A/1.136 W + RC 해석해(rel 1e-7), 4.8 V/10 Ω −0.48 A/2.304 W, 부호, 릴레이·H4 개방 시 I=0 & R2 지속, 히터 비전기부하(0.532 W), ESR 단자 강하 I·0.47 & I=0이면 0, 누설 v/220 + R2 유지, ESR 직렬 합산, v≥0 클램프, 전하·에너지 보존, dt 절반 수렴, 10 Ω 변형 |
| test_sensors.py | 9 | 5 V→2.389 V(raw 978), 포화 5.233 V, LSB 5.11 mV, 탭 차분·잡음 상관(cov≈−var(tap)), NTC 25 °C=2.5 V, 저온·단선 동일 포화, 단락, 가상 개조 센서, INA219 null≠0 A, 부호 보정, 고착·AREF·탭역전 플래그 |
| test_thermal.py | 7 | 히터 전력·PWM, 1차 응답 해석해, NTC 지연·결합, HEAT 기본 잠금(HARDWARE_LOCKED), 원 NTC에서 TEMP_INVALID 거부, 52 °C 소프트 정지, 60 °C 트립 |
| test_controller.py | 30 | 부트 자체점검(SELF_TEST 3샘플, PASS/WARN/FAIL, 실패 래치·SELFTEST 재점검, raw 흔들림, 리셋 원인)/LOCKED/NOSYNC, ARM≠출력, 릴레이 50 ms 시퀀서(OK,PENDING), 4.80 V·1.60 V 정지(재시작 없음, ADC 양자화 반영), 5.05/1.70 래치·RESET 조건, 0.35 V, 히터 VALID 전용 보호·PWM≤128·히터 1개, 하트비트 5 s, CONFLICT/DEADTIME 200 ms, seq 중복·OLDSEQ·wrap, STOP 상시 수락, TIMEOUT·LEAK 2셀 제한, SYNC, CGT 레이아웃·논리 마스크, **truth 비참조 보호**, 워치독 리셋, **하네스 매핑 없는 POWER 잠금**, **NTC 단락 시작 거부(TEMP_INVALID)·TEMP_SENSOR_FAULT·lockMask bit6**, **CHARGE_NO_RESPONSE / TAP_STEP**(단위+시나리오), 정상 램프·ESR 계단 오검출 없음, AREF READY→LOCKED, 포화 상시 트립 |
| test_uart.py | 17 | CRC `123456789→0x29B1`, 손상/형식/소문자/길이 거부, 엄격 정수, 필드 수, 최악 프레임 ≤192 B, 스트림 재조립(노이즈·`$` 재시작·오버플로), seq wrap·중복·결측 슬롯, 생성 로그 파싱·1 Hz, CRC 오류는 결함 창 안에서만, `ina219_raw.jsonl` 형식·관측 전류와 일치, INA219 미설치 = 읽기 없음 |
| test_schema.py | 8 | 스키마 동일성, 예제 샘플, 합성 불변조건, 생성 레코드 4종 스키마, `validate-dataset` PASS 및 변조 탐지, CALIBRATED 강제 조건, 전 파라미터 provenance |
| test_reproducibility.py | 6 | 동일 seed/config 바이트 동일, wall-clock은 operational만, seed 파생 순서 무관, 부분 생성=전체 생성, config/seed 변경 시 해시 변경, 중단 시 `status=incomplete` |
| test_no_leakage.py | 6 | 관측에 truth 필드 없음, 제어기 모듈 truth import 없음, 피처셋 규칙, run_id 그룹 분할, param_group 분할(N-05), boundary 기본 제외 |
| test_scenario.py | 24 | 전 패밀리 커버, YAML `OFF` 문자열, 15종 무효 시나리오 오류 메시지, 전역 안전 플래그, 반복·파라미터 샘플링 기록, 고장 3중 의미+지연, 요청≠적용 시 음성 라벨, 정지 중 ESR 비관측, 전이 모호 창 |
| test_export.py | 6 | CSV/Parquet, 보정 스텁(τ≈5000 s, 합성 → CALIBRATED 거부), HC595 역순 매핑 왕복, CLI 장치 경로 거부·`python -m` 진입, SVG 리포트 |
| test_firmware_equivalence.py | 6 | 펌웨어 호스트 시뮬레이터와 CGA·CGE 순서 일치 — 고장/트립, 한계/시퀀서, **부팅 자체점검·SELFTEST** 3개 스크립트 |

## 3. 물리 손검산·수치 검증 (`check-physics`, `demo_outputs/check_physics.json`)

| 항목 | 기준(명세 §3.5) | 생성기 | 허용오차 |
|---|---|---|---|
| 4×5 F 등가 C | 1.25 F | 1.25 F | 정확 |
| τ_bleed | 5000 s | 5000 s; 적분 5000 s 후 v = 0.441455 (해석 1.2·e⁻¹ = 0.441455) | rel 1e-6 |
| 22 Ω 충전 τ / 초기 I / P | 27.5 s / 0.227 A / 1.14 W | 27.5 s / 0.22727 A / 1.1364 W; R2 포함 RC 해석해와 rel < 1e-7 | rel 1e-7 |
| 4.8 V·10 Ω 방전 | −0.48 A / 2.30 W | −0.48 A / 2.304 W | 1e-9 |
| 히터 | 0.532 W, 셀 전류 경로 아님 | 0.53191 W; 히터 ON/OFF 두 플랜트의 v 궤적 완전 동일 | 정확 |
| 누설 @1.2 V | R2 1.2 mA + R3 5.45 mA | 1.2 mA + 5.4545 mA | rel 1e-9 |
| ESR 단자 강하 | ΔV ≈ I·0.47 | F-01 t=4 s: I=−0.3554 A, 셀2 단자−내부 = −0.1848 V = I·(0.47+0.05 기본ESR); 관측 셀2 0.777 V vs 셀1 0.936 V; 정지 중(I=0) 차이 0 | 1e-9 |
| 탭 ADC | 5 V→2.389 V, 포화 ≈5.23 V | 2.3889 V(raw 978), 5.2326 V | 1e-4 |
| NTC | 25 °C≈2.5 V, 저온·단선 모두 포화 | 2.5000 V; raw≥1020 경계 ≈25.15 °C; 22 °C·OPEN 모두 raw 1023 `SATURATED_OR_OPEN` | — |
| dt 절반 (0.02→0.01 s) | 수렴 | 기록값(1e-9 반올림) 차 0, 최종상태 차 4.7e-15 V, 이벤트 시각 동일 | 1e-6 V |
| dt 절반 (0.2→0.1 s) | 수렴 | 최종상태 차 1.1e-12 V, 이벤트 시각 동일 | 1e-6 V |
| 전하/에너지 보존 | 모델 손실항과 일치 | 상대 잔차 ≤ 6e-15 (quality_report는 1e-9 반올림이라 0으로 표기) | 1e-6 (검증), 1e-9 (테스트) |
| N-01 1200 s 휴지 | 1.2·e^(−0.24) = 0.94395 V | truth 0.943953 V, 관측 [0.941, 0.946, 0.946, 0.941] V (양자화 5 mV) | — |

참고: ADC 양자화(탭 LSB 5.1 mV) 때문에 정상 충전 종료는 관측 팩이 4.80 V에 도달한 시점(N-02: t=86.2 s,
truth 팩 ≈4.79 V)이다. 테스트에서도 4×1.200 V(=raw 938 → 4.7975 V)로는 정지하지 않음을 확인했다.

## 4. 데이터셋 검증 (`validate-dataset`)

런마다 30개 검사: 스키마 4종(관측/이벤트/truth/manifest), 파일 해시, 합성 불변조건, config_hash 일관성,
RFC3339·t_sim 일치, 단조 증가, 충방전 동시 명령 없음, null 의미(0 채움 없음), INA219 미래 샘플 미사용,
5 Hz 샘플 수, 5:1 텔레메트리, 1 Hz 관측 수, truth 수, v≥0, 히터 비전기부하 항등식, 동시 MOS 없음,
전하·에너지 보존, 파라미터에서 재계산한 손검산값, 이벤트 인과(REQUESTED≤COMMANDED≤APPLIED≤OBSERVABLE,
RELEASED 후행), 라벨=APPLIED 구간, HEAT는 simulation_only, 이벤트 physical_fault_verified=false, 시나리오 기대값,
UART 로그(CRC는 결함 창 안에서만, ≤192 B).

| 데이터셋 | 런 | 결과 |
|---|---:|---|
| `demo_outputs/runs` (small_demo.yaml) | 9 | **PASS** — FAIL 0, WARN 0 (`demo_outputs/validation_result.json`) |
| 전체 `example_scenarios.yaml` (scratch에 생성) | 27 | **PASS** — FAIL 0, WARN 0 |

### 4.1 시나리오별 데이터 품질 (전체 세트, `summarize`)

| 런 | 관측 | 결측% | NTC 포화% | 전류 결측% | 트립 |
|---|---:|---:|---:|---:|---|
| N-01 rest 1200 s | 1201 | 0 | 100 | 0.1 | – |
| N-02 charge | 151 | 0 | 100 | 0.7 | – (PACK_LIMIT 정지 86.2 s) |
| N-03 discharge | 61 | 0 | 100 | 1.6 | – (CELL_UNDERVOLTAGE 16.6 s) |
| F-01 / F-02 ESR | 41 / 91 | 0 | 100 | 2.4 / 1.1 | – |
| F-03 LEAK 1200 s | 1201 | 0 | 100 | 0.1 | – |
| F-04 / F-04c heat (sim-only, 가상 개조 NTC, PWM 128) | 301 / 201 | 0 | 0 | 0.3 / 0.5 | – (F-04c 91.2 s TEMP_SOFT_LIMIT) |
| F-04b heat 원 NTC | 31 | 0 | 100 | 3.2 | – (HEAT `ERR,TEMP_INVALID`) |
| F-05 combined | 301 | 0 | 0 | 0.3 | – |
| S-01 ADC/AREF/drop | 131 | 0 | 91.6 | 0.8 | STALE_SAMPLE, AREF_INVALID, ADC_SATURATED |
| S-01b 하네스 단선 후 충전 | 21 | 0 | 100 | 4.8 | CHARGE_NO_RESPONSE (MOS ON 2.05 s → 5.2 s) |
| S-01c 충전 중 하네스 이탈 | 31 | 0 | 100 | 3.2 | TAP_STEP (10.2 s) |
| S-02 cold vs open | 121 | 0 | 100 | 0.8 | – |
| S-03 short/stuck/noise | 141 | 0 | 0 | 0.7 | TEMP_SENSOR_FAULT (충전 중 NTC 단락, 10.2 s), CELL_OV (READY에서 탭 고착에 의한 **오탐**, 센서 라벨) |
| C-01 UART | 61 | 9.8 | 90.2 | 1.6 | – (프레임 손상 15, 손실 13, 중복 26, seq wrap) |
| C-02 heartbeat | 71 | 11.3 | 88.7 | 1.4 | HEARTBEAT_TIMEOUT, WATCHDOG_RESET |
| C-03 INA219 faults / C-03b 미장착 | 91 / 31 | 0 | 100 | 28.6 / 100 | – |
| L-01 / L-01b boundary | 41 / 41 | 0 | 100 | 2.4 | PACK_OV / CELL_OV |

NTC 포화율 100%는 주변 22 °C에서 원 회로가 포화하기 때문이다(결측이 아니라 `SATURATED_OR_OPEN`, 온도 null).
"전류 결측%"의 기저값(≈1/관측수)은 t=0 첫 레코드 시점에 아직 INA219 폴링 샘플이 없기 때문이다(MISSING).

### 4.2 고장 onset 지연 (requested → applied → observable)

| 고장 | requested→applied | applied→observable | 비고 |
|---|---|---|---|
| ESR (방전/충전 중) | 12.5–18.9 ms (UART 명령 전송 + RLY1 10 ms) | ≈0.18 s (다음 5 Hz 샘플); F-05는 5.2 s (전류가 흐르기 시작할 때까지) | 정지 중 ESR은 OBSERVABLE 없음 |
| LEAK | 3.4–3.9 ms | 9.6 s (누적 추가 방전 ≥2 LSB) | |
| HEAT (가상 개조 NTC) | 2.3–4.0 ms | 4.2–24.2 s (열·NTC 지연, PWM 128) | 원 NTC에서는 명령 자체 거부 |

### 4.3 전송 계층 (데모 C-01)

Nano→Pi 프레임 195개 중 손상 13(전부 Pi에서 CRC 거부, rx_crc_err=13), 손실 7, 중복 17(CGT 중복 4건 제거),
seq wrap 1회, 관측 41개 중 33 OK + 8 `MISSING_TELEMETRY`(측정값 null). 데모 전체 최대 프레임 102 B (≤192).
데모 C-02: 링크 단절 8 s → t=14.6 s HEARTBEAT_TIMEOUT 래치, 복구 후 SYNC→RESET→ARM.
충전/방전 시작은 펌웨어 시퀀서대로 릴레이 ON 후 50 ms 뒤 MOS ON(`CGA …,OK,PENDING`), 정지 후 50 ms 뒤 릴레이 OFF.

### 4.4 Export·분할 (전체 세트, Parquet, `--split-by run_id`)

train 4799 / val 462 / test 152 행 + OOD 분할 `held_out_fault_intensity` 91(F-02), `held_out_sensor_shift` 131(S-01).
L-01 boundary 런은 기본 제외. `deployment_like_prevalence`(정상 0.95) train 클래스 수: normal 3160, LEAK 112,
HEAT 40, multi_fault 11, sensor_fault 9, i2c/transport 각 1 → 정상 비율 94.9%. `balanced_training`은
split 내 최소 클래스 수에 맞춘 표본 선택(train: 4–12개/클래스). 비율은 `export_manifest.json`에 기록.
데모(9 runs)는 해시 분할상 test가 비어 있다(런 수가 적음) — 소량 데모의 한계.

## 5. 비교 차트 (`demo_outputs/report/`, truth=점선, 관측=실선, 공백=결측)

- `normal_charge.svg`, `normal_discharge.svg`: 팩 전압(관측 탭 vs truth Σv), 전류(INA219 vs truth), R17/R21 전력.
- `esr_step.svg`: 셀2 단자 계단(부하 중) vs 정지 중 무변화.
- `leak_slope.svg`: 셀1(220 Ω+R2) vs 셀2(R2만) 기울기.
- `heat_ntc.svg`: 가상 히터, truth 셀 온도 vs NTC 관측(지연), PWM 명령, 52 °C 정지.
- `uart_gaps.svg`: CRC/손실로 인한 관측 공백.
- `sensitivity_capacitance.svg`: C 4.5/5.0/5.5 F 충전 곡선 범위(모델 불확실성, 예상 실측 곡선 아님).

정적 SVG(마크다운 문서용)이므로 hover/툴팁은 없다. 수치 표는 본 문서와 각 런의 `quality_report.json`.

### 5.1 민감도 (OFAT, 잡음 off)

| 변동 | N-02 충전 종료 [s] | N-03 방전 종료 [s] | N-01 600 s 후 v1 [V] | F-04 셀4 최고 [°C] |
|---|---:|---:|---:|---:|
| 기준 | 85.4 | 15.6 | 1.06431 | 27.62 |
| C ×0.9 / ×1.1 | 77.0 / 94.0 | 14.0 / 17.2 | 1.05021 / 1.07598 | 27.62 |
| 기본 ESR ×0.5 / ×2 | 85.2 / 86.0 | 15.6 | 1.06431 | 27.62 |
| R2 ×0.95 / ×1.05 | 85.6 / 85.2 | 15.6 | 1.05760 / 1.07040 | 27.62 |
| R_th ×0.7 / ×1.3 | 85.4 | 15.6 | 1.06431 | 26.81 / 28.16 |
| C_th ×0.7 / ×1.3 | 85.4 | 15.6 | 1.06431 | 28.50 / 26.91 |
| R17 넷리스트 10 Ω | 38.6 | 15.6 | 1.06431 | 27.62 |

## 5.2 실측 수집기와의 동일성 (data-collector `tests/test_generator_parity.py`)

학습에 쓴 입력이 실측에도 같은 의미로 존재하도록, 이 생성기의 가상 Pi(`cg_sim/normalize.py`)와 실측 수집기
(`2026-02-elev/data-collector`, `cg_collector/fusion.py`)는 같은 규칙을 쓴다. 수집기 저장소의 교차 시험이 각 런의
`nano_uart.log` 와 `ina219_raw.jsonl` 을 **실측 수집기 코드로 재처리**(두 로그를 시각순 스트리밍 병합)해 이 생성기의 `observations.jsonl`/`events.jsonl` 과 비교한다.

| 항목 | 규칙 (양쪽 동일) |
|---|---|
| 레코드 단위 | 1 Hz 슬롯마다 1개. CGT 없는 슬롯은 `record_status=MISSING_TELEMETRY`(측정값 null) — 텔레메트리 재개 시/종료 시 기록 |
| `t_sim_s` | 실험 경과시간: 런(시나리오) 시작 기준의 Nano 샘플 시각 추정치(Nano millis + 최소 오프셋). `nano_millis` 는 원시 가동시간 |
| `nano_adc_*_raw` | Pi 가 CGT 직후 RAW 요청, CGT 수신 후 0.19 s 안의 CGD 만 결합 |
| 기록 시점 | 슬롯은 다음 CGT 수신 또는 CGT 후 0.6 s 에 기록 (그 사이 오프셋 보정이 반영됨) |
| 전류 (INA219) | Nano 샘플 시각 − 5 ms 이전에 측정되고 CGT 수신 시각까지 Pi 가 받은(`available_utc`) 읽기 중 최신. 나이는 Nano 샘플 시각 기준, 0.5 s 초과 시 `MISSING`. 센서 미설치 = 읽기 없음 → null + `INA219_UNAVAILABLE` |
| `fault_requested` | **호스트가 보낸 ESR/LEAK/HEAT 요청만**. 시나리오가 모델에 직접 주입한 SENSOR/UART/I2C/AREF 고장은 Pi 가 요청한 것이 아니므로 제외(이벤트·`fault_modeled_applied` 에만 기록) |
| 요청 종료 | 호스트 정지(`HOST`), OFF/TRIP/SYNC(자동 재동기 SYNC 포함), **Pi 가 실제 수신한** Nano 정지 CGE(TIMEOUT/TRIP/한계 사유), Pi 가 BOOT CGE 를 받은 시점의 `NANO_RESET`, 거절 `REJECTED_<사유>` |
| 이벤트 | 같은 어휘(REQUESTED/FAULT_REJECTED/COMMANDED/TRIPPED/RESET/BOOT, 값은 정수). 생성기는 가상 Nano 내부 이벤트 기반 라벨이므로 프레임 손실 시 실측보다 많을 수 있음(수집기는 eventSeq 공백 수를 `events_lost_before` 로 기록) |

결과 (2026-10-14): 데모 9개 런 + 전체 예제 27개 런 모두 통과. 측정·RAW·명령·품질·전류(`pack_current_a`, `current_quality`,
`ina219_sampled_utc`, `current_age_s`) 필드와 `t_sim_s` 는 **완전 일치**(27개 런 최대 차 0). 요청 상태는 Nano 이벤트가 슬롯 경계 ±50 ms 에 걸린 경우에만 (진실 시각 vs 추정 시각 차이로)
인접 슬롯으로 갈릴 수 있고, 전송 오류 카운터는 런 합계가 같고 인접 레코드로 1건까지 옮겨질 수 있다.

## 6. 실패·검증 불가 항목과 남은 위험 (정직한 목록)

검증 실패 항목: **없음** (133/133 테스트, 2개 데이터셋 validate-dataset PASS).

검증할 수 없었던 것(실측 부재):

1. 모든 MODEL_ASSUMPTION 값(C 공차, 기본 ESR, PC817 CTR, 열 상수, ADC 잡음, INA219 특성) — `model_assumptions.md`.
2. 하네스 셀 매핑, RLY1/RLY2 NO/NC, R17 실장값(22 vs 10 Ω), MP1584 출력, REF3025 실제값.
3. 가상 제어기와 실제 펌웨어의 **완전한** 동등성. `tests/test_firmware_equivalence.py` 가 펌웨어 저장소의
   호스트 시뮬레이터(실제 C++ 제어 로직)와 `VirtualNano` 에 같은 ADC 값·명령·시각을 넣어 세 시나리오
   (고장 주입/트립, 정상 한계/시퀀서/dead-time/CHARGE_NO_RESPONSE/히터 한계/ESR 타임아웃,
   부팅 자체점검 실패·래치·SELFTEST 재점검·raw 흔들림·상태별 SELFTEST 거절)에서
   **CGA 응답과 CGE 이벤트 순서(코드·셀·요청·명령·사유)가 일치**함을 확인한다. 이 교차 시험으로
   OFF 응답(`NONE`), RELAY_ON 사유(`HOST`), 정지 이벤트의 requested 값, 트립 시 이벤트 순서와 즉시 릴레이 개방,
   DISARM 이벤트, 릴레이가 닫혀 있는 동안 ACTIVE 유지, 부팅 시 CGV→BOOT→STATE(SELF_TEST) 순서, ARM 거절 사유 순서를 펌웨어에 맞췄다.
   남은 차이: 이벤트 `millis` 와 텔레메트리 시점은 루프 시간 분해능(펌웨어 10 ms 폴링) 때문에 비교하지 않으며,
   CGT/CGS 필드 값의 프레임 단위 일치는 시험하지 않았다. 펌웨어 체크아웃이 없으면 이 시험은 skip 된다.
4. OBSERVABLE 판정 기준(2 LSB, 0.5 °C)은 휴리스틱이며 실제 탐지기 성능과 무관.
5. 열 데이터(F-04/F-05)는 가상 개조 NTC + 가정 열 상수 기반 `simulation_only` — 원 회로에서는 25 °C 이하
   온도 관측 불가, 실물 히터 무인 시험의 근거로 쓸 수 없다.
6. 보정 CLI는 C/τ만 추정하는 스텁. 나머지 보정은 `calibration_plan.md`의 계획 단계.
7. 성능: 순수 Python RK4로 시뮬레이션 1초당 약 5 ms(전체 세트 5,690 s → 27 s). 7일(604,800 s) 단일 런은
   약 45분 예상(스트리밍 기록이라 메모리는 일정, 실제 7일 런은 실행하지 않음).

**앞의 단계(SCHEMA_COMPATIBLE, PHYSICS_TESTED, SIMULATION_INTEGRATED 일부)를 통과했다는 것이 실제 하드웨어의
충방전·고장 주입·무인 운용 안전을 의미하지 않는다.** `MEASURED_CALIBRATED`는 미달성.
