# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Static SVG comparison charts for the validation report (spec 11.4).

Small multiples share the time axis; every panel has ONE y axis and unit.
Truth (simulator latent state) is drawn dashed, observations solid, so the two
layers never rely on colour alone.  Palette: validated categorical slots 1-3.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .export import read_jsonl

COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
W, PANEL_H, LEFT, RIGHT, TOP = 760, 170, 70, 150, 46


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 10) for i in range(int((hi - start) / step + 1e-9) + 1)]


def _fmt(v: float) -> str:
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


def figure(title: str, panels: list[dict], xlabel: str = "t_sim [s]", note: str = "") -> str:
    """panels: [{"ylabel": str, "series": [{"name", "x", "y", "dash"?}]}]"""
    xs = [x for p in panels for s in p["series"] for x, y in zip(s["x"], s["y"]) if y is not None]
    x0, x1 = (min(xs), max(xs)) if xs else (0, 1)
    pw = W - LEFT - RIGHT
    h = TOP + len(panels) * (PANEL_H + 28) + 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" '
           f'font-family="system-ui,-apple-system,Segoe UI,sans-serif" role="img" aria-label="{title}">',
           f'<rect width="{W}" height="{h}" fill="{SURFACE}"/>',
           f'<text x="{LEFT}" y="22" font-size="15" font-weight="600" fill="{INK}">{title}</text>',
           f'<text x="{LEFT}" y="38" font-size="11" fill="{INK2}">{note}</text>']
    for pi, p in enumerate(panels):
        top = TOP + pi * (PANEL_H + 28) + 8
        ys = [y for s in p["series"] for y in s["y"] if y is not None]
        y0, y1 = (min(ys), max(ys)) if ys else (0, 1)
        pad = (y1 - y0) * 0.08 or max(abs(y1) * 0.05, 0.01)
        y0, y1 = y0 - pad, y1 + pad

        def sx(x):
            return LEFT + (x - x0) / ((x1 - x0) or 1) * pw

        def sy(y):
            return top + PANEL_H - (y - y0) / ((y1 - y0) or 1) * PANEL_H
        for t in _ticks(y0, y1):
            out.append(f'<line x1="{LEFT}" x2="{LEFT + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}" '
                       f'stroke-width="1"/>')
            out.append(f'<text x="{LEFT - 6}" y="{sy(t) + 4:.1f}" font-size="10" text-anchor="end" '
                       f'fill="{INK2}">{_fmt(t)}</text>')
        out.append(f'<text x="14" y="{top + PANEL_H / 2:.0f}" font-size="11" fill="{INK2}" '
                   f'transform="rotate(-90 14 {top + PANEL_H / 2:.0f})" text-anchor="middle">{p["ylabel"]}</text>')
        if pi == len(panels) - 1:
            for t in _ticks(x0, x1, 8):
                out.append(f'<text x="{sx(t):.1f}" y="{top + PANEL_H + 16}" font-size="10" text-anchor="middle" '
                           f'fill="{INK2}">{_fmt(t)}</text>')
            out.append(f'<text x="{LEFT + pw / 2}" y="{top + PANEL_H + 34}" font-size="11" text-anchor="middle" '
                       f'fill="{INK2}">{xlabel}</text>')
        out.append(f'<line x1="{LEFT}" x2="{LEFT + pw}" y1="{top + PANEL_H}" y2="{top + PANEL_H}" stroke="{INK2}" '
                   f'stroke-width="1"/>')
        labels = []
        for si, s in enumerate(p["series"]):
            color = s.get("color", COLORS[si % len(COLORS)])
            segs, cur = [], []
            for x, y in zip(s["x"], s["y"]):
                if y is None:                       # gaps stay gaps (never zero-filled)
                    if cur:
                        segs.append(cur)
                    cur = []
                else:
                    cur.append(f"{sx(x):.1f},{sy(y):.1f}")
            if cur:
                segs.append(cur)
            dash = ' stroke-dasharray="6 4"' if s.get("dash") else ""
            for seg in segs:
                if len(seg) == 1:
                    cx, cy = seg[0].split(",")
                    out.append(f'<circle cx="{cx}" cy="{cy}" r="2.5" fill="{color}"/>')
                else:
                    out.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="{color}" stroke-width="2" '
                               f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')
            last = next(((x, y) for x, y in zip(reversed(s["x"]), reversed(s["y"])) if y is not None), None)
            if last:
                labels.append([sy(last[1]), s["name"], color, dash])
        # direct labels at the line ends (text in ink, mark in colour), de-collided inside the panel
        labels.sort(key=lambda l: l[0])
        for i in range(1, len(labels)):
            labels[i][0] = max(labels[i][0], labels[i - 1][0] + 13)
        overflow = (labels[-1][0] - (top + PANEL_H - 4)) if labels else 0
        for lab in labels:
            ly = lab[0] - max(overflow, 0)
            out.append(f'<line x1="{LEFT + pw + 6}" x2="{LEFT + pw + 20}" y1="{ly:.1f}" y2="{ly:.1f}" '
                       f'stroke="{lab[2]}" stroke-width="2"{lab[3]}/>')
            out.append(f'<text x="{LEFT + pw + 24}" y="{ly + 4:.1f}" font-size="10" fill="{INK}">{lab[1]}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _load(run_dir: Path):
    obs = list(read_jsonl(run_dir / "observations.jsonl"))
    tr = list(read_jsonl(run_dir / "truth.jsonl"))
    return obs, tr


def _col(rows, f):
    return [f(r) for r in rows]


def _cell(r, i):
    return r["cell_voltage_v"][i]


def make_report_charts(dataset: Path, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    runs = {p.parent.name.split("__")[0]: p.parent for p in Path(dataset).glob("*/manifest.json")}

    def find(prefix):
        return next((d for k, d in sorted(runs.items()) if k.startswith(prefix)), None)

    def save(name, svg):
        (out / name).write_text(svg)
        made.append(name)

    for prefix, name, rname, pkey in (("N-02", "normal_charge.svg", "R17", "p_charge_resistor_w"),
                                      ("N-03", "normal_discharge.svg", "R21", "p_discharge_resistor_w")):
        d = find(prefix)
        if not d:
            continue
        obs, tr = _load(d)
        to, tt = _col(obs, lambda r: r["t_sim_s"]), _col(tr, lambda r: r["t_sim_s"])
        save(name, figure(f"{d.name}: pack voltage, current and {rname} power", [
            {"ylabel": "pack [V]", "series": [
                {"name": "observed (ADC taps)", "x": to, "y": _col(obs, lambda r: r["cumulative_tap_voltage_v"][3])},
                {"name": "truth sum v_cap", "x": tt, "y": _col(tr, lambda r: sum(r["v_cap_internal_v"])), "dash": 1}]},
            {"ylabel": "current [A]", "series": [
                {"name": "observed INA219", "x": to, "y": _col(obs, lambda r: r["pack_current_a"])},
                {"name": "truth", "x": tt, "y": _col(tr, lambda r: r["i_pack_true_a"]), "dash": 1}]},
            {"ylabel": f"{rname} power [W]", "series": [
                {"name": f"truth P({rname})", "x": tt, "y": _col(tr, lambda r: r[pkey]), "dash": 1}]}],
            note="synthetic; truth dashed, Pi observation solid; gaps = missing samples"))
    d = find("F-01")
    if d:
        obs, tr = _load(d)
        to, tt = _col(obs, lambda r: r["t_sim_s"]), _col(tr, lambda r: r["t_sim_s"])
        save("esr_step.svg", figure(f"{d.name}: ESR 0.47R on cell 2 (terminal step only while current flows)", [
            {"ylabel": "cell voltage [V]", "series": [
                {"name": "cell 2 observed", "x": to, "y": _col(obs, lambda r: _cell(r, 1))},
                {"name": "cell 1 observed", "x": to, "y": _col(obs, lambda r: _cell(r, 0))},
                {"name": "cell 2 truth v_cap", "x": tt, "y": _col(tr, lambda r: r["v_cap_internal_v"][1]),
                 "dash": 1}]},
            {"ylabel": "current [A]", "series": [
                {"name": "truth I", "x": tt, "y": _col(tr, lambda r: r["i_pack_true_a"]), "dash": 1}]}],
            note="ESR applied windows from events.jsonl; at I=0 the R1 insertion is (nearly) unobservable"))
    d = find("F-03")
    if d:
        obs, tr = _load(d)
        to, tt = _col(obs, lambda r: r["t_sim_s"]), _col(tr, lambda r: r["t_sim_s"])
        save("leak_slope.svg", figure(f"{d.name}: 220R leak on cell 1 vs R2-only bleed on cell 2", [
            {"ylabel": "cell voltage [V]", "series": [
                {"name": "cell 1 observed", "x": to, "y": _col(obs, lambda r: _cell(r, 0))},
                {"name": "cell 2 observed", "x": to, "y": _col(obs, lambda r: _cell(r, 1))},
                {"name": "cell 1 truth", "x": tt, "y": _col(tr, lambda r: r["v_cap_internal_v"][0]), "dash": 1}]}],
            note="R2 1k bleed continues on every cell; the leak adds ~v/220 on cell 1 only"))
    d = find("F-04")
    if d:
        obs, tr = _load(d)
        to, tt = _col(obs, lambda r: r["t_sim_s"]), _col(tr, lambda r: r["t_sim_s"])
        k = max(range(4), key=lambda i: max(r["cell_temp_true_c"][i] for r in tr))
        save("heat_ntc.svg", figure(f"{d.name} (SIMULATION ONLY): heater cell {k + 1}", [
            {"ylabel": "temperature [C]", "series": [
                {"name": "NTC observed", "x": to, "y": _col(obs, lambda r: r["cell_temperature_c"][k])},
                {"name": "truth cell", "x": tt, "y": _col(tr, lambda r: r["cell_temp_true_c"][k]), "dash": 1}]},
            {"ylabel": "heater PWM", "series": [
                {"name": "PWM commanded", "x": to, "y": _col(obs, lambda r: r["heater_pwm_command"][k])}]}],
            note="virtual revised NTC divider + exaggerated thermal assumptions; 52C soft stop; not a hardware test"))
    d = find("C-01")
    if d:
        obs, tr = _load(d)
        to, tt = _col(obs, lambda r: r["t_sim_s"]), _col(tr, lambda r: r["t_sim_s"])
        save("uart_gaps.svg", figure(f"{d.name}: observation gaps from CRC errors / drops", [
            {"ylabel": "pack [V]", "series": [
                {"name": "observed", "x": to, "y": _col(obs, lambda r: r["cumulative_tap_voltage_v"][3])},
                {"name": "truth", "x": tt, "y": _col(tr, lambda r: sum(r["v_cap_internal_v"])), "dash": 1}]}],
            note="missing telemetry is null (gap), never zero-filled; truth is unaffected by transport faults"))
    return made


def sensitivity_chart(out: Path) -> str:
    """N-02 pack-voltage envelope for C x0.9 / x1.0 / x1.1 (truth, noise off)."""
    from .scenario import expand_runs
    from .scheduler import simulate
    series = []
    for name, c in (("C 4.5 F", 4.5), ("C 5.0 F", 5.0), ("C 5.5 F", 5.5)):
        cfg = {"schema_version": "cg_sim_config_v1", "seed": 3, "physics_dt_s": 0.05,
               "sensor": {"simulate_sensor_noise": False},
               "scenarios": [{"id": "N-02_sens", "duration_s": 150, "initial_voltage_v": [0.3] * 4,
                              "params": {"capacitance_f": c},
                              "actions": [{"t_s": 0, "type": "ARM"}, {"t_s": 1, "type": "CHARGE", "enable": True}]}]}
        tr = simulate(expand_runs(cfg)[0]).truth_w.records
        series.append({"name": name, "x": [r["t_sim_s"] for r in tr], "y": [sum(r["v_cap_internal_v"]) for r in tr],
                       "dash": c != 5.0})
    svg = figure("Sensitivity: N-02 charge, pack truth voltage vs capacitance assumption",
                 [{"ylabel": "pack [V]", "series": series}],
                 note="model uncertainty band, not an expected measured curve")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sensitivity_capacitance.svg").write_text(svg)
    return "sensitivity_capacitance.svg"


if __name__ == "__main__":      # pragma: no cover
    import sys
    print(json.dumps(make_report_charts(Path(sys.argv[1]), Path(sys.argv[2]))))
