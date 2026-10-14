<!-- Author: Yongho Ahn <nanhosoft@gmail.com> -->
# demo_outputs — 소량 합성 예시 데이터 (SYNTHETIC)

**합성(synthetic) 데이터입니다. 실측이 아니며, 실물 하드웨어 운용 승인이 아닙니다.**
(`source="synthetic"`, `physical_fault_verified=false`, `physical_harness_verified=false`)

재현 명령 (저장소 루트에서, 결과 파일은 바이트 단위로 동일하게 재생성됨 — `manifest.json`의 `operational` 영역만 예외):

```bash
python -m cg_sim generate --config examples/small_demo.yaml --out demo_outputs/runs --emit-uart
python -m cg_sim validate-dataset --path demo_outputs/runs --report demo_outputs/validation_result.json
python -m cg_sim summarize --path demo_outputs/runs > demo_outputs/summary.txt
python -m cg_sim report --path demo_outputs/runs --out demo_outputs/report --sensitivity
python -m cg_sim export --path demo_outputs/runs --format csv --split-by run_id --out demo_outputs/export
```

| 경로 | 내용 |
|---|---|
| `runs/<run_id>/` | `manifest.json`, `truth.jsonl`(ML 입력 금지), `observations.jsonl`(normalized_sample_v1, 1 Hz), `events.jsonl`(fault_event_v1), `nano_uart.log`(가상 CG-UART-1.0 프레임), `quality_report.json` |
| `runs/dataset_manifest.json` | 런 목록·content hash |
| `validation_result.json` | `validate-dataset` 결과 (9 runs, PASS) |
| `summary.txt` | `summarize` 출력 |
| `report/*.svg` | truth(점선) vs 관측(실선) 비교 차트 |
| `export/` | `sensor_only` CSV + `export_manifest.json`. 용량 때문에 `sensor_plus_control/*.csv`는 저장소에서 제외(위 export 명령으로 재생성) |

시나리오 패밀리: 정상 충전(N-02)·방전(N-03), ESR(F-01), 누설(F-03), 히터 simulation-only(F-04),
ADC/NTC 이상(S-01, S-02), UART 오류(C-01, C-02).
