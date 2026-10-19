<!-- Author: Yongho Ahn <nanhosoft@gmail.com> -->
# 수학 모델 (math_model)

모든 식은 **가상 모델**이다. 넷리스트(NETLIST)가 보장하는 것은 연결 관계뿐이며, 값·극성·접점 종류는
실물 검증 전이다. 구현 위치를 함께 적는다.

## 1. 계층 구조

```text
truth (electrical.Plant: v_i, T_i, T_ntc,i)            -> truth.jsonl            (ML 입력 금지)
  -> virtual hardware applied state (scheduler._apply)  -> events.jsonl APPLIED/RELEASED
  -> analog inputs (탭 단자전압, TEMP_OUT)                -> sensors.NanoAdcFrontEnd
  -> Nano ADC raw (A0..A7, bandgap)                      -> controller.VirtualNano (관측만 사용)
  -> CG-UART-1.0 frames (CGT/CGS/CGE/CGA/CGD/CGV/CGK)    -> nano_uart.log
  -> Pi edge collector (+ INA219 I2C)                     -> observations.jsonl (normalized_sample_v1)
```

## 2. 전기 모델 (`cg_sim/electrical.py`)

부호: 직렬 전류 **+ = 충전**, − = 방전. 상태 `v_i ≥ 0` (커패시터 내부 전압).

```text
I_bleed,i = v_i / R2_i                          R2 = 1 kΩ, 항상 존재 (NETLIST)
I_extra,i = leak_i · min(g_opto,i · max(v_i − V_ce,sat, 0) / R3_i,  CTR·I_LED)   R3 = 220 Ω
I_int,i   = v_i / R_int,i                        (옵션, 기본 비활성 — R2와 이중계산 금지)
C_i dv_i/dt = I_series − I_bleed,i − I_extra,i − I_int,i
```

직렬 경로 (RLY2 접점과 H4 INA219 경로가 모두 닫혀야 함):

```text
R_esr,i  = R_esr_base,i + inserted_i · R1_i          R1 = 0.47 Ω (NETLIST), base = 0.05 Ω (가정)
R_series = Σ R_esr,i + R_wire + R_relay + R_shunt + R_MOS
충전만:   I = max(0, (V_s − Σv) / (R17 + R_series))   R17 = 22 Ω (INTENT) | 10 Ω (NETLIST 변형)
방전만:   I = −Σv / (R21 + R_series)                   R21 = 10 Ω
경로 개방: I = 0  (R2/R3 셀 내부 누설은 계속)
```

동시 ON(제어기가 금지)은 테브난 등가(`G = 1/R17 + 1/R21`)로 계산하되 `simultaneous_charge_discharge_s`로
집계되어 검증에서 FAIL이 된다.

**단자(탭) 전압**: ADC는 내부 v가 아니라 누적 단자 전압을 본다.

```text
tap_k = Σ_{j≤k} ( v_j + I_series · R_esr,j )
```

따라서 ESR 삽입의 전압 계단은 `I·R1`이며 `I=0`이면 0이다. (단순화: 셀 기본 ESR을 셀 보드 단자와 직렬로 두고
R2는 U1 양단(v_i)에 둔다. 오차는 `I_cap·R_esr_base / R2` 수준.)

**히터 R5(47 Ω)** 는 +5V_Cell에서 공급되며 위 전기식 어디에도 나타나지 않는다(열 입력만).

### 손검산 기준 (자동 테스트 `tests/test_physics.py`, `cg-sim check-physics`)

| 항목 | 식 | 값 |
|---|---|---|
| 직렬 등가 C | 1/Σ(1/C_i) | 1.25 F |
| R2 방전 시정수 | C·R2 | 5000 s (83.3 분) |
| 22 Ω 충전 시정수 | R17·C_eq | 27.5 s (R2 포함 시 1.25/(1/22+1/4000)=27.35 s) |
| 빈 팩 충전 초기 | 5/22, 5²/22 | 0.2273 A, 1.136 W |
| 4.8 V 방전 초기 | −4.8/10, 4.8²/10 | −0.48 A, 2.304 W |
| 히터 전출력 | 5²/47 | 0.532 W (셀 전류 경로 아님) |
| R2 / R3 누설 @1.2 V | 1.2/1000, 1.2/220 | 1.2 mA, 5.45 mA (R2는 유지) |

## 3. 수치 적분

- 고정 스텝 RK4, 상태 33차원(v, T, T_ntc + 전하·에너지 적분기). 이벤트 사이 구간 `Δ`를
  `n = ceil(Δ/dt)` 등분해 정확히 이벤트 시각에서 끊는다(시간은 정수 µs로 관리).
- 스위칭은 **적용 시각**(명령 + 릴레이/PC817/MOS 지연)에서만 바뀐다. 측정(5 Hz 샘플, INA219 폴,
  truth 기록)은 같은 시각의 스위칭보다 먼저 처리한다.
- `v_i < 0`은 0으로 클램프하고 클램프로 버린 전하·에너지를 별도 항으로 보존식에 넣는다.
- 보존 검사(`Plant.conservation`): `C_i Δv_i = ∫I − ∫I_bleed − ∫I_extra − ∫I_int (+clamp)`,
  `ΔE_cap = E_supply − E_R17 − E_R21 − E_series − E_bleed − E_leak − E_int − E_clamp`.
- dt 절반 수렴: dt 0.02→0.01 s 및 0.2→0.1 s 모두 최종 상태 차 < 1e-11 V, 이벤트 시각 동일.

## 4. 열 모델 (`cg_sim/thermal.py`, 모두 MODEL_ASSUMPTION)

```text
P_heater,i = (pwm_i/255) · V5² / R5
C_th,i dT_i/dt = η_i P_heater,i + I²(R_esr_base,i + inserted_i·R1·f_R1) − (T_i − T_amb)/R_th,i + Σ_adj k (T_j − T_i)
dT_ntc,i/dt = (T_i − T_ntc,i) / τ_ntc
```

`f_R1`(외부 0.47 Ω 저항 발열 중 셀로 가는 비율) 기본 0.1 — 외부 저항 발열을 셀에 모두 넣지 않는다.

## 5. 센서 모델 (`cg_sim/sensors.py`)

**누적 탭 ADC (A0..A3, 47k/43k, AREF 2.5 V)**

```text
V_adc = (V_tap·(1+gain_err) + offset) · 43/90
raw_k = clip(round(V_adc/V_ref,actual · 1023 + n_k), 0, 1023),  n_k ~ N(0, σ)   (4회 변환 평균 → 반올림)
펌웨어 환산: tap = raw · 2.5/1023 · 90/43 (공칭값; 실제 AREF/저항 오차를 모름)
cell_1 = tap_0,  cell_k = tap_k − tap_{k−1}
```

5.0 V → 2.389 V (raw 978), 포화 5.233 V, 1 LSB = 5.11 mV(탭 기준). 잡음은 **탭 채널별 독립**이므로
셀 차분 잡음은 인접 셀 간 음의 상관(cov ≈ −var(tap))을 갖는다(테스트로 확인).

**NTC (A4..A7)**: `R(T)=R25·exp(B(1/T−1/298.15))`, `V=5·R/(10k+R)`, 분압 없이 2.5 V AREF에 직결.
25 °C → 2.5 V, raw ≥ 1020은 약 **25.15 °C 이하**에서 발생 → `SATURATED_OR_OPEN`, 온도 null.
단선(OPEN)도 5 V → 동일한 raw 1023. 단락(SHORT) → raw 0 → `SHORT_OR_LOW`.
`sensor_revision: revised_divider_2p5v`(가상, simulation_only)는 TEMP_OUT을 1/2로 나눠 저온에서도 VALID.

**품질 규칙 (프로토콜 §5)**: `ADC_SATURATED`(탭 raw≥1020), `TAP_INVERSION`(tap_k < tap_{k−1} − 50 mV,
음수 차분 그대로 보고), `AREF_INVALID`(bandgap raw ∉ [380,540]), `STALE`(2 주기 이상 샘플 없음),
`PACK_NEAR_ZERO`(경고). 셀 값은 의존 탭이 포화/AREF 이상/STALE이면 −32768.

**INA219 (Pi I²C)**: `raw = sign_install·(I·(1+g)+offset) + N(0,σ)` → LSB 양자화, ±3.2 A 범위.
미장착 → null + `INA219_UNAVAILABLE`, I²C 오류 → `I2C_ERROR`, 지연 → 샘플 나이가 0.5 s 초과면 `MISSING`.
부호 보정은 정규화 계층(`ina219_sign_correction`)에서만.

## 6. 가상 제어기 (`cg_sim/controller.py`)

CG-UART-1.0(펌웨어 `docs/uart_protocol.md`)과 `docs/safety_states.md` §1–§3b를 따른다.

- 상태: BOOT_SAFE → SELF_TEST(5 Hz 샘플 3회, 부팅 자체점검) → READY/LOCKED → ARMED → ACTIVE → TRIPPED.
- 부팅 자체점검(펌웨어 0.2.0, 펌웨어 `docs/self_test.md` 와 동일): 출력 OFF 상태의 3샘플에서 AREF·탭 포화·탭 역전·
  raw 흔들림(최대−최소 > 10 LSB)·NTC 단락·교정값을 보고 `CGE SELF_TEST,0,<실패>,<경고>,PASS|WARN|FAIL` 을 낸다.
  실패(리셋 원인 제외)는 LOCKED 로 래치(lockMask bit7 `SELF_TEST_FAILED`, ARM → `SELF_TEST_FAILED`)되고 `SELFTEST`
  재점검 통과까지 유지된다. 가상 Nano 의 경고는 항상 `CAL_NOMINAL`·`SIM_OR_BENCH` 를 포함한다.
  시나리오의 t = 0 센서 고장(SENSOR_FAULT)은 **전원 투입 시점부터 존재**하는 것으로 보고 부팅 전에 적용한다.
  LOCKED = 모든 게이트 잠김 **또는** 측정 불신(AREF 이상, 탭 역전, STALE); READY에서 이런 측정 오류가 생기면
  LOCKED로, 회복되면 READY로 돌아간다. 워치독/브라운아웃 부팅은 TRIPPED(WATCHDOG_RESET/BROWNOUT_RESET).
- 보호 우선순위(매 5 Hz 샘플, §2): 1 AREF 이상(ARMED→TRIP / READY→LOCKED) · 2 탭 포화(SELF_TEST 이후 모든
  상태에서 TRIP `ADC_SATURATED`) · 3 팩 ≥5.05 V `PACK_OV` · 4 셀 ≥1.70 V `CELL_OV` · 5 탭 역전(ARMED) ·
  6 VALID 온도 ≥60 °C `OVER_TEMP` · 6a 출력 ON 중 NTC `SHORT_OR_LOW`/`ADC_INVALID` → `TEMP_SENSOR_FAULT`(15) ·
  6b 충전 중 임의 탭이 200 ms 사이 300 mV 초과 하강 → `TAP_STEP`(14) · 6c 팩 <1.0 V에서 충전 MOS ON 후
  3 s 안에 +100 mV 미만 → `CHARGE_NO_RESPONSE`(13) · 7–9 정상 정지(4.80 V/1.60 V/0.35 V, 재시작 없음) ·
  10–11 히터 정지(TEMP_INVALID / 52 °C). 타이머: 하트비트 5 s, 샘플 간격 >600 ms `STALE_SAMPLE`,
  충방전 900 s, ESR 600 s, LEAK 1800 s, HEAT 300 s(PWM 변경은 연장 안 함).
- 인터록(§3): 충전·방전 배타 + dead-time 200 ms, 릴레이 시퀀서(릴레이 ON → 50 ms → MOS ON, 응답 `OK,PENDING`;
  MOS OFF → 50 ms → 릴레이 OFF), LEAK 동시 2셀, HEAT 동시 1셀·PWM ≤128(초과 시 `ERR,CONCURRENCY`).
  CHARGE/DISCHARGE/ESR/LEAK/HEAT 시작은 **현재 샘플이 있고 AREF가 유효할 때** 어느 셀이든 NTC
  `SHORT_OR_LOW`/`ADC_INVALID`이면 `ERR,TEMP_INVALID`. `SATURATED_OR_OPEN`은 히터만 막거나 멈춘다.
- CGS `lockMask`: bit0..5 + bit6 `TEMP_SENSOR_FAULT`(유효 샘플의 구별 가능한 NTC 이상).
- 하네스 단선 모델: `SENSOR_FAULT sensor: HARNESS fault: DISCONNECT`(또는 `TAP … OPEN`)는 43k 풀다운에 의해
  해당 탭 ADC 입력을 0 V로 만든다(빈 팩과 구분 불가 → 6c, 충전 중 이탈 → 6b).

입력은 **ADC raw뿐**이다(테스트: 탭 ADC 고착 시 truth 팩이 4.80 V를 넘어도 충전 지속; 하네스 단선 시 truth 팩은
오르지만 관측은 0 V). 실물 기본 빌드는 모든 게이트가 잠겨 ARM이 `ERR,HARDWARE_LOCKED`이며 POWER 게이트는
하네스 매핑 게이트를 포함한다(매핑 미검증 → 모든 액추에이터 잠금). 생성기는
`virtual_model_mapping_assumed=true`일 때만 POWER/ESR/LEAK를, 추가로 `virtual_heater_safety_model_enabled`일 때만
HEAT를 **가상으로** 해제한다(CGV flags: HOST_SIM_BUILD=1, 물리 검증 비트 0..6은 항상 0).
가상 Pi 호스트는 Nano가 SELF_TEST를 벗어날 때까지(최대 5 s, 100 ms 간격) ARM 전송을 미룬다.

## 7. 고장 이벤트와 라벨

`REQUESTED`(시나리오/호스트) → `COMMANDED`(Nano GPIO, CGE) → `APPLIED`(가상 하드웨어, 지연/고착 반영) →
`OBSERVABLE`(모델 기반 판별 가능성 휴리스틱: ESR `|I|·R1 ≥ 2 LSB`, LEAK 누적 추가 방전 ≥ 2 LSB,
HEAT NTC VALID 및 0.5 °C 상승) → `RELEASED`. 라벨(`truth.target_*`)은 APPLIED 구간만 양성이며,
APPLIED/RELEASED 경계 ±`label_transition_window_s`(기본 1 s)는 `label_ambiguous=true`.
센서·UART·I²C 고장은 별도 라벨 축(`target_sensor_fault`, `target_transport_fault`, `target_i2c_fault`).

## 8. Pi 측 시간 정합 (`cg_sim/normalize.py`)

- CGT의 `millis`와 수신 시각으로 부트 epoch별 오프셋을 **러닝 최소값**으로 추정(프레임 전송시간 보정).
  샘플 시각 = `millis/1000 + offset`. 재부팅(millis 감소 또는 CGE BOOT)이면 epoch 증가.
- 중복 CGT(seq·millis 동일)는 버리고 카운트, seq wrap(65535→0) 허용, 1 Hz 슬롯 공백은
  `MISSING_TELEMETRY` 레코드(측정값 null, 0 채움 없음)로 기록.
- INA219 결합: 샘플 시각 − 5 ms 이전에 취득되고 **CGT 수신 시점까지 이미 도착한** 최신 샘플만 사용.
