<!-- Author: Yongho Ahn <nanhosoft@gmail.com> -->
# 출처(provenance)와 한계 (provenance_and_limits)

## 1. 이 데이터는 무엇인가

- `cg_sim`이 만드는 모든 레코드는 **합성(synthetic)** 이다: `source="synthetic"`,
  `physical_fault_verified=false`, `physical_harness_verified=false`, `calibration_id=null`.
  이 불변조건은 JSON Schema(`normalized_sample_v1`, `fault_event_v1`, `run_manifest_v1`)와
  `validate-dataset`의 의미 검사로 강제되며, 위반 시 FAIL.
- 합성 데이터는 **실측이 아니다.** 실측 데이터(`measured_normal`, `measured_fault_injection`)와 섞지 않는다.
  같은 스키마를 쓰는 것은 다운스트림(AI·백엔드·대시보드)의 구조를 고정하기 위함이다.
- 이 생성기와 그 결과물은 **실물 하드웨어 충·방전, 고장 주입, 히터 운용, 무인 장시간 운용의 승인이 아니다.**
  `hardware_operable=true`는 "정상 운용 한계 안에 있고 펌웨어가 (게이트 검증 후) 받아들일 수 있는 명령만 사용한
  시나리오"라는 분류일 뿐이며, 실행 허가가 아니다.
- 결정론: 동일 config + seed + 동일 패키지 버전 → 출력 파일 바이트 동일. 실제 생성 시각(wall clock)은
  `manifest.json`의 `operational` 영역에만 있고 content hash에서 제외된다.

## 2. 레코드 출처 필드

| 필드 | 위치 | 의미 |
|---|---|---|
| `generator_version`, `seed`(run seed), `config_hash` | 모든 관측 레코드 | 재현 키 |
| `manifest.seeds` | 런 manifest | master seed, run seed, param_group, 파생 규칙 |
| `manifest.parameters` | 런 manifest | 값/단위/source_level/source_note (CALIBRATED 시 해시·보고서) |
| `manifest.files`, `content_hash` | 런 manifest | 파일별 SHA-256, 레코드 수 |
| `scenario_domain` | 관측·이벤트·manifest | `hardware_compatible_model` / `simulation_only` / `simulation_only_boundary` |
| `evidence` | 이벤트 | CGE 코드·사유, 모델 파라미터(지연, g_opto 등), `physical_harness_verified=false` |
| CGV `flags` | nano_uart.log | HOST_SIM_BUILD(bit9)=1, 물리 검증 비트(0..6)=0, 가상 해제 비트(10..13) |

## 3. 계층 분리 (누출 방지)

- `truth.jsonl`은 시뮬레이터 내부 상태다. 실제 장치에는 없으므로 **ML 입력에 쓰면 누출**이다.
  관측 레코드에는 truth 필드가 없다(`no_truth_fields_in_observations` 검사, `tests/test_no_leakage.py`).
- 가상 제어기는 truth를 읽지 않는다(모듈 import 정적 검사 + 고착 ADC 시나리오 테스트).
- export는 `sensor_only`(명령/고장 마스크 제외)와 `sensor_plus_control`(운영 상태 예측용)을 분리하고,
  타깃은 `target_*` 접두로 truth에서만 가져온다. `fault_requested`/`fault_modeled_applied`는 어떤 피처 셋에도 없다.
- 분할은 run_id 또는 param_group 단위(같은 런/같은 가상 셀 세트가 train/test에 동시에 들어가지 않음).
  N-05 반복 세션은 같은 셀 세트이므로 독립 표본으로 과장하지 않는다(`--split-by param_group` 권장).
- `simulation_only_boundary`(L-01) 런은 export에서 기본 제외.

## 4. 알려진 한계 (검증 불가 또는 단순화)

1. **하네스·매핑**: H5/H6/H3/H2 ↔ H_/H8/H7/H1 쌍, 8핀/2핀 케이블, 셀 극성은 미검증. 논리 셀 ID 표는 가정.
2. **릴레이 접점**: RLY1(ESR)·RLY2(팩) NO/NC 미확정. 모델은 "코일 ON = 삽입/연결"로 가정.
3. **PC817**: 기본 g_opto=1은 이상적 상한. 실제 CTR/포화전압/저전압에서 누설 전류는 더 작을 수 있다.
4. **NTC**: 원 회로는 약 25.15 °C 이하에서 포화하고 단선과 구분 불가. 원 회로 그대로면 가상 펌웨어도
   HEAT를 `TEMP_INVALID`로 거부한다. 가열 데이터는 가상 개조 센서(`revised_divider_2p5v`)를
   `simulation_only` 영역에서만 쓴다.
5. **열 모델**: 모든 열 상수는 추정. F-04c/데모 히터 런은 펌웨어 PWM 상한(128)에서 52 °C 소프트 정지를
   보이기 위해 **과장된** 열 가정(C_th 0.3 J/K, R_th 300 K/W)을 쓴다.
6. **셀 모델**: 이상 커패시터 + 직렬 ESR. 전압/온도 의존 C, 유전 흡수, 자가 누설(기본 비활성), 다공 전극의
   다중 시정수는 없다. 열화·SOH·리튬 화학 모델은 범위 밖.
7. **ADC**: 10 bit 양자화, 4회 평균, 가우시안 잡음, 채널별 이득/오프셋 옵션. RC 필터(≈2 ms)와 mux 안정화,
   첫 변환 버림은 200 ms 주기 대비 무시(모델 안 함).
8. **INA219**: 모듈이 BOM에 없음. 션트·분해능·잡음 가정. 실제 변환 평균/버스 전압 측정은 모델 안 함.
9. **전원 레일**: +5V_Cell은 이상 전압원(리플·부하 강하 없음). PARAM 동작으로 계단 변화만 가능.
10. **릴레이 채터링/바운스, 접점 온도, MOS 바디 다이오드 역전류**: 미구현(바운스는 명세상 옵션 — 미구현으로 명시).
11. **UART**: 바이트 단위 오류 대신 프레임 단위 손상/손실/중복과 고정 지연+지터. Pi 시계 드리프트는
    `nano_clock_ppm`만 지원(기본 0).
12. **보정**: `calibrate`는 C와 R2 시정수만 추정하는 스텁. ESR·누설·열·ADC·INA219 보정은 미구현.
13. **펌웨어 변경 추종**: 2026-10-14 펌웨어 리뷰 후 변경(POWER 게이트에 하네스 매핑 포함, trip 13–15,
    NTC 이상 시 시작 거부, lockMask bit6, READY→LOCKED, 포화 상시 트립, dead-time 200 ms,
    릴레이 50 ms 시퀀서, LEAK 2셀/HEAT 1셀/PWM≤128, ESR 600 s/LEAK 1800 s)을 문서 기준으로 반영했다.
    2026-10-19 펌웨어 0.2.0 의 부팅 자체점검(SELF_TEST 3샘플, CGE SELF_TEST, 실패 래치·lockMask bit7, `SELFTEST`
    명령)도 반영했고 `tests/test_firmware_equivalence.py` 의 세 번째 스크립트(`self_test`)로 실제 펌웨어와 대조한다.
    S-03의 탭 ADC 고착은 READY 상태에서도 (오탐) CELL_OV 트립을 일으킨다 — 센서 고장 라벨과 전기 고장 라벨이
    분리되어 있음을 보여주는 사례로 남겨 두었다.
14. **펌웨어 동등성**: 가상 제어기는 프로토콜/안전상태 문서 기반 재구현이며 실제 MCU 코드와 바이트 단위
    동일성을 검증하지 않았다(펌웨어 골든 트랜스크립트와의 교차 실행은 미수행). 문서에 없는 세부(예: HEAT 시작 시
    52 °C 이상이면 `LIMIT`, 하트비트/STALE 판정 순서, 트립 시 릴레이 50 ms 지연 개방)는 추정이다.
15. **Pi 측 수집기**: 실측 수집기는 별도 저장소(`cg_collector`)다. 합성 정규화 레코드는 그와 같은 추가 필드
    (`controller_locks`, `power_requested`, `fault_request_last_ended`, `fault_commanded`,
    `fault_physical_observed=null`, `pack_relay_commanded_known`)를 내보내지만, 수집기 코드를 그대로
    재사용하지 않았으므로 필드 의미의 세부 차이는 e2e 비교로 확인해야 한다. 두 출력 모두
    `normalized_sample_v1` 스키마를 통과한다.
