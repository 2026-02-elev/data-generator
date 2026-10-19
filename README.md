<!-- Author: Yongho Ahn <nanhosoft@gmail.com> -->
# cellguard-simulator (`cg_sim`) — CellGuard 4셀 슈퍼커패시터 합성 데이터 생성기

> ## 반드시 읽을 것
> - 이 패키지가 만드는 데이터는 **합성(synthetic)** 이다. **실측이 아니다.** 모든 레코드에
>   `source="synthetic"`, `physical_fault_verified=false`, `physical_harness_verified=false`가 고정된다.
> - 이 생성기·예제·검증 결과는 **실물 하드웨어의 충·방전, 고장 주입(ESR/LEAK), 히터 운용, 무인 장시간 운용을
>   승인하지 않는다.** 회로 모델은 검증되지 않은 PCB(2026-09-18 넷리스트)와 설계 의도, 가정값에 기반한다.
> - CLI는 **오프라인 파일 생성기**다. 실제 직렬 포트·GPIO에 접근하지 않으며 `/dev/tty*` 등 장치 경로 출력은 거부한다.

물리 기반(4셀 직렬 슈퍼커패시터 + R2 1kΩ 상시 부하 + R3 220Ω 누설 + R1 0.47Ω ESR + R5 47Ω 히터) 모델에서
truth → 가상 하드웨어 → Nano ADC → CG-UART-1.0 프레임 → Pi 정규화(`normalized_sample_v1`) 계층을 분리해
재현 가능한 시계열과 라벨을 생성한다. 실측 수집기(`cg_collector`)와 같은 스키마로 출력한다.

## 설치

Python ≥ 3.11.

```bash
pip install -r requirements-dev.txt        # 테스트에 사용한 고정 버전 (numpy, PyYAML, jsonschema, pytest, pyarrow, pandas)
pip install -e .                           # cg-sim 콘솔 스크립트 (또는 python -m cg_sim)
pip install -e ".[parquet,dev]"            # Parquet export + pytest (선택)
```

`cg-sim <command>`와 `python -m cg_sim <command>`는 같은 진입점(`cg_sim.cli:main`)이다.

## 재현 명령

```bash
python -m pytest -q                                                    # 133 passed (펌웨어 동등성 시험 포함: ../arudino-firmware 또는 CELLGUARD_FIRMWARE_DIR 필요)

# 소량 데모 (demo_outputs/ 와 바이트 동일하게 재생성됨; manifest.operational 만 다름)
cg-sim validate-config  --config examples/small_demo.yaml
cg-sim generate         --config examples/small_demo.yaml --out demo_outputs/runs --emit-uart
cg-sim validate-dataset --path demo_outputs/runs --report demo_outputs/validation_result.json
cg-sim summarize        --path demo_outputs/runs
cg-sim report           --path demo_outputs/runs --out demo_outputs/report --sensitivity
cg-sim export           --path demo_outputs/runs --format csv --split-by run_id --out demo_outputs/export

# 전체 시나리오 세트 (명세 §6의 N-01..N-05, F-01..F-06, S-01..S-03, C-01..C-03, L-01; 27 runs, 약 30 s)
cg-sim generate         --config examples/example_scenarios.yaml --out runs/full --emit-uart
cg-sim validate-dataset --path runs/full
cg-sim export           --path runs/full --format parquet --split-by run_id     # pyarrow 없으면 CSV로 대체
cg-sim generate         --config examples/example_scenarios.yaml --out runs/sub --scenarios F-01_esr_cell2,C-01_uart_crc_loss_dup_wrap

# 물리 손검산·dt 수렴·민감도, 보정 스텁
cg-sim check-physics --sensitivity --json physics.json
cg-sim calibrate --input runs/full --out cal/       # 합성 입력이면 CALIBRATED 라벨을 거부(설계상)
```

## 출력 구조

```text
<out>/dataset_manifest.json
<out>/<run_id>/
  manifest.json        상태(complete/incomplete), config_hash, seeds, 파라미터(value/unit/source_level/source_note),
                       샘플링 값, 파일 SHA-256, content_hash; 실제 생성 시각은 "operational" 영역에만
  truth.jsonl          시뮬레이터 내부 상태 + target_* 라벨 (ML 입력 금지)
  observations.jsonl   normalized_sample_v1 (Pi 관점, 1 Hz; 결측은 null + MISSING, 0 채움 없음)
  events.jsonl         fault_event_v1 (REQUESTED / COMMANDED / APPLIED / OBSERVABLE / RELEASED / TRIPPED / ...)
  nano_uart.log        --emit-uart: "<t_s> <P>N|N>P> <frame>" CRC-16/CCITT-FALSE 프레임 (SIMULATED DEVICE)
  ina219_raw.jsonl     --emit-uart: 가상 Pi 의 INA219 읽기마다 1줄 (ina219_raw_v1: sampled_utc, available_utc, current_a(부호 보정, VALID 외 null),
                       quality, raw{register_current_a, sign_correction}) — 실측 수집기 ina219-*.jsonl 과 같은 형식. 미설치 시나리오는 빈 파일
  quality_report.json  보존식, 5Hz→1Hz 샘플 수, 결측/포화율, 전송 통계, onset 지연, 불변조건
```

## 패키지 구성

| 모듈 | 역할 |
|---|---|
| `parameters.py` | 모든 파라미터의 값·단위·근거수준(NETLIST/INTENT/DATASHEET/MODEL_ASSUMPTION/CALIBRATED), CALIBRATED 강제 조건 |
| `topology.py` | 셀 ↔ 커넥터/ADC/PWM/HC595 비트(역순) 매핑, 논리 마스크 변환 |
| `state.py` / `electrical.py` / `thermal.py` | truth 상태, RK4 전기·열 모델, 보존 검사, 손검산 |
| `sensors.py` | 47k/43k 탭 ADC, NTC 분압·2.5 V 포화, INA219(Pi) |
| `controller.py` | 가상 Nano 안전 FSM (CG-UART-1.0 + safety_states 기준, ADC 관측만 사용) |
| `protocol.py` | 프레임/CRC/필드/코드, 스트림 재조립 |
| `scheduler.py` | 이벤트 시계(µs), 5 Hz 샘플·1 Hz CGT, 가상 UART·호스트·INA219, 결함 주입, 기록 |
| `scenario.py` | YAML DSL 엄격 검증, 런 확장, 시드 파생 |
| `normalize.py` | Pi 측 시간정합·정규화 |
| `validation.py` / `export.py` / `calibration.py` / `report.py` / `cli.py` | 검증, 내보내기, 보정 스텁, SVG 차트, CLI |

## 시나리오 DSL 요약

최상위: `schema_version: cg_sim_config_v1`, `seed`, `fixed_epoch_utc`, `physics_dt_s`, (고정) `sample_period_s: 0.2`,
`telemetry_period_s: 1.0`, 파라미터 섹션(`pack/model/switching/thermal/sensor/controller/transport/host`),
`runtime`(`enable_real_uart`·`physical_*_verified`는 false만 허용), `dataset`, `assumptions`, `scenarios`.

시나리오: `id`(패밀리 접두 `N-01`… 필수), `duration_s`, `scenario_domain`
(`hardware_compatible_model` | `simulation_only` | `simulation_only_boundary`), `hardware_operable`,
`initial_voltage_v`, `initial_temperature_c`, `params`, `param_sampling`, `repeats`, `simulation_override`
(`virtual_heater_safety_model_enabled`, `sensor_revision`), `split`, `tags`, `actions`.

액션 `type`: `ARM`, `OFF`, `TRIP`, `RESET`, `SYNC`, `MCU_RESET`, `CHARGE`/`DISCHARGE`(`enable`),
`ESR`/`LEAK`(`cell_id`, `enable`), `HEAT`(`cell_id`, `pwm` ≤128), `SENSOR_FAULT`(NTC OPEN/SHORT/STUCK/NOISE/CLEAR,
TAP OPEN/STUCK/NOISE/CLEAR, ADC SAMPLE_DROP, HARNESS DISCONNECT), `AREF_FAULT`, `UART_FAULT`
(CRC_CORRUPT/DROP/DUPLICATE/DISCONNECT/HOST_SILENT), `I2C_FAULT`(OFFLINE/ERROR/DELAY/SHUNT_ERROR), `PARAM`.
공통: `t_s`, `duration_s`(자동 해제), `expect: ACCEPTED|REJECTED`.
알 수 없는 키/액션, 범위 밖 cell_id, 기간 밖 시각, override 없는 HEAT, boundary 영역 밖의 정상 한계 초과는
명확한 오류로 거부된다. HEAT는 기본 잠금이며 `simulation_only` + override에서만 가상으로 동작한다
(원 NTC 회로에서는 약 25 °C 이하 포화로 펌웨어가 `TEMP_INVALID`로 거부 — 가상 개조 센서로만 가열 데이터 생성).

## 문서

- `docs/math_model.md` — 식, 적분, 센서·제어·라벨 정의
- `docs/model_assumptions.md` — 전체 파라미터 근거표, 실측 없는 가정과 민감도
- `docs/provenance_and_limits.md` — 출처 필드, 누출 방지, 알려진 한계
- `docs/calibration_plan.md` — 실측 보정 계획(현재 C/τ만 스텁 구현)
- `docs/validation_report.md` — 재현 명령, 테스트·검증 결과, 허용오차, 남은 위험

작성: Yongho Ahn <nanhosoft@gmail.com>


## 실측 수집기와의 동일성

`t_sim_s` 는 합성·실측 모두 **실험 경과시간**(런 시작 기준)이며, 결측 텔레메트리 슬롯, RAW(CGD) 결합,
`fault_requested`(호스트 요청만)와 이벤트 규칙은 `2026-02-elev/data-collector` 와 같다. 수집기 저장소의
`tests/test_generator_parity.py` 가 이 저장소의 `demo_outputs` 의 `nano_uart.log` + `ina219_raw.jsonl` 을 실측 수집기 코드로 재처리해 비교한다
(자세한 규칙: `docs/validation_report.md` §5.2).
