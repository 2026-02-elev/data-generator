# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Command line interface: ``cg-sim <command>`` == ``python -m cg_sim <command>``.

The CLI is an OFFLINE file generator.  It never opens serial ports or GPIO;
output paths that look like devices (/dev/*, tty*, COMn) are refused.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import GENERATOR_VERSION

BANNER = ("SYNTHETIC DATA - virtual model of an unverified PCB; not measured; "
          "not a hardware operation authorization")


def _safe_out(path: str) -> Path:
    p = Path(path)
    s = str(p.resolve())
    if s.startswith("/dev/") or re.match(r"^(tty|cu\.|COM\d+)", p.name, re.I) or s.startswith("/sys/") \
            or s.startswith("/proc/"):
        raise SystemExit(f"refusing to write to device-like path {path!r}: cg-sim never drives real ports")
    return p


def cmd_validate_config(a) -> int:
    from .scenario import ConfigError, expand_runs, load_config
    try:
        runs = expand_runs(load_config(a.config))
    except ConfigError as e:
        print(f"INVALID: {a.config}")
        for err in e.errors:
            print(f"  - {err}")
        return 2
    print(f"VALID: {a.config} -> {len(runs)} run(s)")
    for r in runs:
        print(f"  {r.run_id:40s} {r.family}  {r.duration_s:>8g}s  {r.domain:26s} hardware_operable={r.hardware_operable}")
    return 0


def cmd_generate(a) -> int:
    from .scenario import ConfigError, expand_runs, load_config
    from .scheduler import generate_dataset
    out = _safe_out(a.out)
    only = [x.strip() for x in a.scenarios.split(",")] if a.scenarios else None
    try:
        runs = expand_runs(load_config(a.config), only)
    except ConfigError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(BANNER)
    ds = generate_dataset(runs, out, emit_uart=a.emit_uart)
    print(f"[cg-sim] {len(ds['runs'])} run(s) written to {out} (status {ds['status']})")
    return 0 if ds["status"] == "complete" else 1


def cmd_validate_dataset(a) -> int:
    from .validation import validate_dataset
    res = validate_dataset(Path(a.path))
    report = Path(a.report) if a.report else Path(a.path) / "validation_result.json"
    report.write_text(json.dumps(res, indent=2))
    for r in res["results"]:
        fails = [c for c in r["checks"] if c["status"] in ("FAIL", "WARN")]
        n_pass = sum(1 for c in r["checks"] if c["status"] == "PASS")
        print(f"{r['run_id']:40s} PASS={n_pass:<3d} " + ("" if not fails else
              "; ".join(f"{c['status']} {c['check']}: {c['detail']}" for c in fails)))
    print(f"[cg-sim] validation {res['status']}: {res['runs']} run(s), {res['failed_checks']} failed check(s), "
          f"{res['warnings']} warning(s) -> {report}")
    return 0 if res["status"] == "PASS" else 1


def cmd_export(a) -> int:
    from .export import export_dataset
    man = export_dataset(Path(a.path), a.format, a.split_by, Path(a.out) if a.out else None,
                         include_boundary=a.include_boundary)
    print(f"[cg-sim] export ({man['format']}, split by {man['split_by']}): " +
          ", ".join(f"{k}={v}" for k, v in man["files"].items()))
    for dc, info in man["dataset_configs"].items():
        print(f"  {dc}: {json.dumps(info['class_counts'], sort_keys=True)}")
    return 0


def cmd_summarize(a) -> int:
    from .validation import find_runs
    runs = find_runs(Path(a.path))
    print(f"{'run_id':36s} {'family':6s} {'domain':26s} {'dur_s':>7s} {'obs':>6s} {'miss%':>6s} {'Tsat%':>6s} "
          f"{'Imiss%':>6s} {'events':>6s} trips")
    for rd in runs:
        m = json.loads((rd / "manifest.json").read_text())
        q = json.loads((rd / "quality_report.json").read_text()) if (rd / "quality_report.json").exists() else None
        if q is None:
            print(f"{m['run_id']:36s} status={m['status']}")
            continue
        oq = q["observation_quality"]
        trips = ",".join(t["trip"] for t in q["counts"]["trips"]) or "-"
        print(f"{m['run_id']:36s} {m['family']:6s} {m['scenario_domain']:26s} {m['duration_s']:7g} "
              f"{q['counts']['observation_records']:6d} {100 * oq['missing_record_rate']:6.1f} "
              f"{100 * oq['temperature_saturated_rate']:6.1f} {100 * oq['current_missing_rate']:6.1f} "
              f"{q['counts']['events']:6d} {trips}")
    return 0


def cmd_calibrate(a) -> int:
    from .calibration import calibrate
    rep = calibrate([Path(p) for p in a.input], _safe_out(a.out))
    print(f"[cg-sim] calibration ({rep['status']})")
    print(f"  data sha256: {rep['data_sha256']}  sources: {rep['input_sources']}")
    print(f"  tau_bleed_s: {rep['results']['tau_bleed_s']}")
    print(f"  C from rest: {rep['results']['capacitance_from_rest_f']}  C from charge: "
          f"{rep['results']['capacitance_from_charge_f']}")
    print(f"  CALIBRATED label allowed: {rep['calibrated_label_allowed']}"
          + (f" ({rep['refusal_reason']})" if rep["refusal_reason"] else ""))
    return 0


def cmd_check_physics(a) -> int:
    from .validation import physics_checks, sensitivity
    res = {"physics": physics_checks()}
    if a.sensitivity:
        res["sensitivity"] = sensitivity()
    text = json.dumps(res, indent=2, default=float)
    if a.json:
        Path(a.json).write_text(text)
    print(text)
    return 0


def cmd_report(a) -> int:
    from .report import make_report_charts, sensitivity_chart
    out = _safe_out(a.out)
    made = make_report_charts(Path(a.path), out)
    if a.sensitivity:
        made.append(sensitivity_chart(out))
    print(f"[cg-sim] wrote {len(made)} chart(s) to {out}: {', '.join(made)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cg-sim", description=f"CellGuard synthetic data generator {GENERATOR_VERSION}. "
                                + BANNER)
    p.add_argument("--version", action="version", version=GENERATOR_VERSION)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("validate-config", help="strictly validate a scenario/config YAML")
    s.add_argument("--config", required=True)
    s.set_defaults(func=cmd_validate_config)
    s = sub.add_parser("generate", help="generate a synthetic dataset (offline files only)")
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--scenarios", help="comma separated scenario ids (default: all)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--emit-uart", dest="emit_uart", action="store_true", default=None,
                   help="write nano_uart.log (virtual frames, SIMULATED DEVICE)")
    g.add_argument("--no-emit-uart", dest="emit_uart", action="store_false")
    s.set_defaults(func=cmd_generate)
    s = sub.add_parser("validate-dataset", help="JSON Schema + semantic validation of a generated dataset")
    s.add_argument("--path", required=True)
    s.add_argument("--report", help="where to write the JSON result (default <path>/validation_result.json)")
    s.set_defaults(func=cmd_validate_dataset)
    s = sub.add_parser("export", help="export CSV/Parquet with group split")
    s.add_argument("--path", required=True)
    s.add_argument("--format", choices=["csv", "parquet"], default="csv")
    s.add_argument("--split-by", choices=["run_id", "param_group"], default="run_id")
    s.add_argument("--out")
    s.add_argument("--include-boundary", action="store_true",
                   help="also export simulation_only_boundary runs (excluded by default)")
    s.set_defaults(func=cmd_export)
    s = sub.add_parser("summarize", help="per-run summary table")
    s.add_argument("--path", required=True)
    s.set_defaults(func=cmd_summarize)
    s = sub.add_parser("calibrate", help="STUB: fit C / bleed tau from measured normalized logs")
    s.add_argument("--input", nargs="+", required=True, help="observations.jsonl files or dataset directories")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_calibrate)
    s = sub.add_parser("report", help="static SVG comparison charts (truth vs observation) for a dataset")
    s.add_argument("--path", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--sensitivity", action="store_true", help="also draw the capacitance sensitivity envelope")
    s.set_defaults(func=cmd_report)
    s = sub.add_parser("check-physics", help="hand-check anchors, dt halving, conservation (+ sensitivity)")
    s.add_argument("--sensitivity", action="store_true")
    s.add_argument("--json")
    s.set_defaults(func=cmd_check_physics)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
