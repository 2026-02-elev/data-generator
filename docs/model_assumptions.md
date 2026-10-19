<!-- Author: Yongho Ahn <nanhosoft@gmail.com> -->
# 모델 가정 공개표 (model_assumptions)

이 문서는 생성기 `cg_sim` v0.2.0이 사용하는 **모든 파라미터**와 그 근거 수준을 공개한다.
아래 표는 `cg_sim/parameters.py`의 기본값 표에서 **자동 생성**한 것이며(재생성 스크립트는 문서 끝),
런마다 실제 사용된 값(시나리오 override·샘플링 결과 포함)은 각 `runs/<run_id>/manifest.json`의
`parameters`(value/unit/source_level/source_note)와 `sampled_params`에 기록된다.

> **어떤 값도 실측(measured)·보정(CALIBRATED)값이 아니다.** `CALIBRATED`는 실측 원본 데이터의 SHA-256,
> 보정 실행 ID, 보정 보고서가 모두 있어야만 붙일 수 있으며(`Param` 생성 시 강제), 합성 데이터를 입력으로 한
> `calibrate`는 이 라벨을 거부한다.

## 근거 수준 정의 (명세 §0.3)

| 코드 | 의미 |
|---|---|
| `NETLIST` | 2026-09-18 PCB1/PCB2 제작 넷리스트에서 확인된 연결·부품값 (전기 연결만 보장, 실장·극성은 미검증) |
| `INTENT` | 설계 의도/운용 요구사항 (예: R17 22Ω 실장 계획, 4.80V 충전 종료) |
| `DATASHEET` | 부품 데이터시트 일반값 (REF3025 2.5V, NTC B3950, ATmega328P 10bit) |
| `MODEL_ASSUMPTION` | 실물 미검증 단순화·추정값. 민감도 분석 대상 |
| `CALIBRATED` | (현재 없음) 실측 데이터로 식별된 값 — 데이터 해시+보고서 필수 |

## 실측이 없는 핵심 불확실 항목 (요약)

| 항목 | 현재 가정 | 왜 불확실한가 | 영향 (민감도, `cg-sim check-physics --sensitivity`) |
|---|---|---|---|
| 셀 용량 C | 5F (INTENT), 넷리스트 텍스트 4.7F | 주문품 공칭, 공차·온도·전압 의존성 미측정 | C ±10% → N-02 충전 종료 77.0–94.0 s (기준 85.4 s), N-03 방전 14.0–17.2 s |
| 셀 기본 ESR | 0.05Ω/셀 | 셀 자체 ESR·리드·접촉 저항 미측정 (0.47Ω R1은 별도 삽입 저항) | ×0.5–×2 → 충전 종료 85.2–86.0 s |
| R2 상시 부하 | 1kΩ (NETLIST) | 저항 공차 | ±5% → N-01 600 s 후 셀1 1.0576–1.0704 V |
| PC817 누설 유효도 g_opto | 1.0 (이상적 상한) | CTR·포화전압·저전압 동작 미측정 | 누설 전류가 v/220Ω보다 작을 수 있음 (`opto_model: ctr_limited` 옵션) |
| 내부 자가누설 | 비활성 | 값 미상, R2와 이중계산 방지 | 장시간 방치 곡선에 직접 영향 |
| 열 모델 (C_th, R_th, η, 결합) | 6 J/K, 50 K/W, 0.8, 0.01 W/K | 셀·기판·히터 열결합 전혀 미측정 | R_th ±30% → F-04(PWM 128) 셀4 최고온도 26.8–28.2 °C (기준 27.6); C_th ±30% → 26.9–28.5 °C |
| NTC 열지연 | 10 s | 센서 접촉·위치 미상 | 히터 응답의 관측 지연 |
| ADC 잡음 | 0.5 LSB/변환, 4회 평균 | 실측 잡음·mux 안정화 미측정 | 셀 차분 잡음(탭 상관) |
| AREF 실제값 | 2.500 V | REF3025 공차·부하 | 2% 편차 → 모든 탭 2% 편향 (S-01 데모) |
| INA219 | 0.1Ω 션트, 0.5 mA 잡음, 0.1 mA LSB | 모듈 미구매·미장착, 설치 방향 미확인 | `ina219_present=false`면 전류는 null |
| 릴레이/스위칭 지연 | RLY1·RLY2 접점 10 ms, MOS·PC817 0 (펌웨어 시퀀서: 릴레이 ON→50 ms→MOS ON) | 접점 종류(NO/NC) 및 시간 미측정 | requested→applied 지연 라벨 |
| 충전 저항 R17 | 22Ω (INTENT) / 10Ω (NETLIST 변형) | 실장값 미확인 | 10Ω → 충전 종료 38.6 s (22Ω: 85.4 s) |
| 셀 하네스 매핑 | 명세 §1.4 표 | 케이블 미검증 | `physical_harness_verified=false` 고정 |

## 전체 파라미터 표 (자동 생성)

### NETLIST

| 그룹 | 파라미터 | 기본값 | 단위 | 근거/주의 |
|---|---|---|---|---|
| pack | `capacitance_netlist_f` | 4.7 | F | PCB1 netlist U1 value text '4.7F' (reference only) |
| model | `discharge_resistance_ohm` | 10.0 | ohm | R21_1 10R 10W discharge load |
| model | `bleed_resistance_ohm` | 1000.0 ×4 | ohm | R2 1k permanently across each U1 |
| model | `leakage_fault_resistance_ohm` | 220.0 ×4 | ohm | R3 220R switched by PC817 (U2) |
| model | `injected_esr_ohm` | 0.47 ×4 | ohm | R1 0.47R 1W inserted/bypassed by RLY1 |
| model | `heater_resistance_ohm` | 47.0 | ohm | R5 47R 2W heater fed from +5V_Cell (not from the cell) |
| sensor | `tap_top_ohm` | 47000.0 ×4 | ohm | R10/R9/R12/R11 47k tap->ADC |
| sensor | `tap_bottom_ohm` | 43000.0 ×4 | ohm | R24/R27/R26/R25 43k ADC->GND |
| sensor | `ntc_pullup_ohm` | 10000.0 | ohm | R7 10k from +5V_Cell |
| sensor | `sensor_revision` | original_direct_2p5v_aref | - | original_direct_2p5v_aref (as built: saturates <= ~25C) or revised_divider_2p5v (virtual only) |

### INTENT

| 그룹 | 파라미터 | 기본값 | 단위 | 근거/주의 |
|---|---|---|---|---|
| pack | `capacitance_f` | 5.0 ×4 | F | Ordered DRL 2.7V 5F part (INTENT); PCB1 netlist text says 4.7F (see capacitance_netlist_f). Not measured. |
| model | `v_supply_v` | 5.0 | V | +5V_Cell from MP1584 U6; output not yet measured |
| model | `charge_resistor_variant` | intent_22ohm | - | intent_22ohm (planned R17=22R 5W) or netlist_10ohm (PCB2 netlist R17_1=10R) |
| model | `charge_resistance_ohm` | 22.0 | ohm | R17_1 planned 22R 5W; netlist says 10R; unverified |
| sensor | `adc_oversample` | 4 | - | Firmware averages 4 conversions per channel per 5Hz sample |
| controller | `normal_stop_pack_v` | 4.8 | V | Normal charge stop, no auto restart |
| controller | `normal_stop_cell_v` | 1.6 | V | Normal per-cell charge stop |
| controller | `trip_pack_v` | 5.05 | V | Pack OV software trip latch |
| controller | `trip_cell_v` | 1.7 | V | Cell OV software trip latch |
| controller | `discharge_stop_cell_v` | 0.35 | V | Discharge stop |
| controller | `heat_soft_off_c` | 52.0 | degC | Heater soft stop (VALID temperature only) |
| controller | `trip_temp_c` | 60.0 | degC | Over-temperature trip (VALID temperature only) |
| controller | `rearm_temp_c` | 45.0 | degC | RESET allowed only below this (VALID temps) |
| controller | `heartbeat_timeout_s` | 5.0 | s | Heartbeat timeout in ARMED/ACTIVE |
| controller | `deadtime_s` | 0.2 | s | Charge<->discharge dead time (firmware safety_states.md 3) |
| controller | `relay_settle_s` | 0.05 | s | Relay ON -> 50ms -> MOS ON; MOS OFF -> 50ms -> relay OFF |
| controller | `max_charge_s` | 900.0 | s | Charge timeout (firmware) |
| controller | `max_discharge_s` | 900.0 | s | Discharge timeout (firmware) |
| controller | `max_esr_s` | 600.0 | s | ESR injection maximum duration per cell (firmware) |
| controller | `max_leak_s` | 1800.0 | s | LEAK injection maximum duration per cell (firmware) |
| controller | `max_heat_s` | 300.0 | s | HEAT maximum duration; PWM changes do not extend it |
| controller | `max_esr_concurrent` | 4 | - | Simultaneous ESR channels (firmware: no extra limit) |
| controller | `max_leak_concurrent` | 2 | - | Simultaneous LEAK cells (firmware) |
| controller | `max_heat_concurrent` | 1 | - | Simultaneous heaters (firmware) |
| controller | `heater_max_pwm` | 128 | - | PWM upper limit (firmware); larger -> ERR,CONCURRENCY |
| controller | `self_test_samples` | 3 | - | 5 Hz samples checked by the power-on self test (POST) |
| controller | `self_test_max_spread_raw` | 10 | LSB | POST: max tap/bandgap raw spread at rest |
| controller | `stale_trip_s` | 0.6 | s | ARMED/ACTIVE sample gap > this -> TRIP STALE_SAMPLE |
| controller | `charge_noresp_pack_v` | 1.0 | V | CHARGE_NO_RESPONSE armed only if pack < this at MOS on |
| controller | `charge_noresp_window_s` | 3.0 | s | CHARGE_NO_RESPONSE observation window |
| controller | `charge_noresp_min_rise_v` | 0.1 | V | Required pack rise within the window |
| controller | `tap_step_drop_v` | 0.3 | V | TAP_STEP: any tap falling more than this in 200 ms while charging |
| controller | `adc_saturation_raw` | 1020 | LSB | raw >= this is saturated (protocol 5.1) |
| controller | `tap_inversion_margin_v` | 0.05 | V | tap[i] < tap[i-1] - margin => TAP_INVERSION |
| controller | `ntc_short_raw` | 5 | LSB | raw <= this is SHORT_OR_LOW |
| controller | `bandgap_valid_min` | 380 | LSB | Bandgap raw window lower bound |
| controller | `bandgap_valid_max` | 540 | LSB | Bandgap raw window upper bound |
| controller | `pack_near_zero_v` | 0.05 | V | PACK_NEAR_ZERO warning threshold |
| controller | `stale_periods` | 2 | - | Missing samples before STALE |
| transport | `uart_baud` | 115200 | baud | 115200 8N1 |
| host | `host_ping_period_s` | 1.0 | s | Pi PING period while ARMED |
| host | `host_resync_on_reconnect` | True | - | Pi sends SYNC after link restore / Nano BOOT |

### DATASHEET

| 그룹 | 파라미터 | 기본값 | 단위 | 근거/주의 |
|---|---|---|---|---|
| pack | `cell_rated_v` | 2.7 | V | Per-cell maximum rating; NOT a charge target |
| model | `opto_ctr` | 0.5 | - | PC817C CTR lower bound (only used by ctr_limited) |
| sensor | `aref_v` | 2.5 | V | REF3025 nominal 2.5V used by firmware conversion |
| sensor | `adc_bits` | 10 | bit | ATmega328P 10-bit ADC |
| sensor | `bandgap_v` | 1.1 | V | ATmega328P internal bandgap (AREF health indicator) |
| sensor | `ntc_r25_ohm` | 10000.0 | ohm | MF52A103F3950 R25 |
| sensor | `ntc_beta_k` | 3950.0 | K | MF52A103F3950 beta |
| sensor | `ina219_lsb_a` | 0.0001 | A | Current LSB for 0.1R shunt calibration |
| sensor | `ina219_range_a` | 3.2 | A | PGA /8 with 0.1R shunt |

### MODEL_ASSUMPTION

| 그룹 | 파라미터 | 기본값 | 단위 | 근거/주의 |
|---|---|---|---|---|
| pack | `initial_voltage_v` | 0.3 ×4 | V | Initial internal capacitor voltage (scenario choice) |
| pack | `initial_temperature_c` | 22.0 ×4 | degC | Initial cell surface temperature |
| model | `basic_esr_ohm` | 0.05 ×4 | ohm | Cell own ESR + leads; unknown initial guess |
| model | `internal_leak_resistance_ohm` | None | ohm | Supercap self-leakage; None = disabled (not double counted with R2) |
| model | `wire_resistance_ohm` | 0.0 | ohm | Harness/trace resistance; ignored by default |
| model | `relay_contact_resistance_ohm` | 0.0 | ohm | RLY2 contact resistance; ignored by default |
| model | `shunt_resistance_ohm` | 0.1 | ohm | External INA219 shunt (typical R100 breakout); module not in BOM |
| model | `mos_resistance_ohm` | 0.0 | ohm | Q3/Q4 Rds(on); ignored by default |
| model | `h4_power_path_closed` | True | - | External INA219 VIN+/VIN- inserted in H4 power path |
| model | `opto_model` | ideal | - | ideal (g_opto scaling) or ctr_limited (LED current x CTR limit) |
| model | `g_opto` | 1.0 ×4 | - | PC817 effective conduction 0..1; 1 = IDEAL UPPER BOUND, uncalibrated |
| model | `opto_vce_sat_v` | 0.0 | V | Phototransistor saturation voltage (ideal 0) |
| model | `opto_led_current_a` | 0.0115 | A | (5V-1.2V)/R4 330R approximate LED current |
| switching | `pack_relay_delay_s` | 0.01 | s | RLY2 operate/release delay |
| switching | `esr_relay_delay_s` | 0.01 | s | RLY1 operate/release delay |
| switching | `opto_delay_s` | 0.0 | s | PC817 switching delay |
| switching | `mos_delay_s` | 0.0 | s | Q3/Q4 switching delay |
| switching | `heater_command_lag_s` | 0.0 | s | Heater PWM command lag |
| switching | `esr_relay_stuck` | none ×4 | - | none / open / closed (virtual relay failure) |
| switching | `opto_fail_open` | False ×4 | - | Virtual PC817 never conducts |
| thermal | `ambient_c` | 22.0 | degC | Ambient temperature |
| thermal | `thermal_capacitance_j_per_k` | 6.0 ×4 | J/K | Cell + board lumped heat capacity (guess) |
| thermal | `thermal_resistance_k_per_w` | 50.0 ×4 | K/W | Cell-to-ambient thermal resistance (guess) |
| thermal | `heater_coupling_eta` | 0.8 ×4 | - | Fraction of R5 heat reaching the cell node |
| thermal | `cell_coupling_w_per_k` | 0.01 | W/K | Adjacent cell thermal coupling |
| thermal | `ntc_lag_s` | 10.0 | s | NTC node first-order lag vs cell node |
| thermal | `esr_resistor_heat_fraction` | 0.1 | - | Fraction of R1 dissipation reaching the cell node |
| thermal | `self_heating_enabled` | True | - | Include I^2*R_esr self heating |
| sensor | `aref_actual_v` | 2.5 | V | True reference output in the virtual rig |
| sensor | `tap_gain_error` | 0.0 ×4 | - | Per-channel gain error (fraction) |
| sensor | `tap_offset_v` | 0.0 ×4 | V | Per-channel offset referred to tap voltage |
| sensor | `adc_noise_counts` | 0.5 | LSB | Gaussian noise sigma per conversion |
| sensor | `revised_divider_ratio` | 0.5 | - | Only for sensor_revision=revised_divider_2p5v |
| sensor | `simulate_sensor_noise` | True | - | False sets all sensor noise to zero |
| sensor | `ina219_present` | True | - | External INA219 on Pi I2C (module not in BOM) |
| sensor | `ina219_noise_a` | 0.0005 | A | INA219 reading noise sigma |
| sensor | `ina219_gain_error` | 0.0 | - | Shunt / calibration gain error |
| sensor | `ina219_offset_a` | 0.0 | A | Offset |
| sensor | `ina219_install_sign` | 1 | - | +1: shunt orientation reads charge as positive |
| sensor | `ina219_sign_correction` | 1 | - | Sign applied by the normalisation layer |
| sensor | `ina219_poll_period_s` | 0.2 | s | Pi I2C polling period |
| sensor | `ina219_poll_phase_s` | 0.15 | s | Pi I2C polling phase |
| sensor | `ina219_max_age_s` | 0.5 | s | Older INA219 samples are not joined (MISSING) |
| controller | `telemetry_seq_start` | 0 | - | Initial CGT seq (set near 65535 to exercise wrap) |
| transport | `uart_latency_jitter_s` | 0.002 | s | Pi-side receive scheduling jitter (uniform 0..x) |
| transport | `nano_clock_ppm` | 0.0 | ppm | Nano millis() clock error |
| transport | `boot_delay_s` | 0.5 | s | Nano reboot time (outputs off) |
| host | `host_poll_raw` | True | - | Pi requests RAW after each CGT to fill nano_adc_*_raw |
| host | `time_guard_s` | 0.005 | s | INA219 sample must be at least this older than the Nano sample |

## 재생성

```bash
python - <<'PY'
from cg_sim.parameters import default_table
for p in default_table().values():
    print(p.group, p.name, p.value, p.unit, p.source_level, p.source_note, sep=" | ")
PY
```
