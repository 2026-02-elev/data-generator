# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Streaming writers and dataset export (CSV always, Parquet when pyarrow exists).

Export rules (spec 8.2 / 9.3):
* group split by run_id (or param_group) - no run is split across train/val/test;
* ``sensor_only`` features exclude every controller command / fault mask column;
  ``sensor_plus_control`` adds the commanded state (operational-state prediction);
* targets come from truth.jsonl and are prefixed ``target_``; they are never features;
* ``balanced_training`` and ``deployment_like_prevalence`` sample-level class
  ratios are recorded in export_manifest.json;
* simulation_only_boundary runs are excluded unless explicitly included.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


def _clean(obj):
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite float in output")
        return round(obj, 9)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def dumps(obj) -> str:
    return json.dumps(_clean(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class JsonlWriter:
    """Line-buffered streaming JSONL writer computing a running SHA-256."""

    def __init__(self, path: Path | None):
        self.path = path
        self.count = 0
        self.sha = hashlib.sha256()
        self.fh = open(path, "w", encoding="utf-8", newline="\n") if path is not None else None

    def write(self, obj) -> None:
        line = dumps(obj) + "\n"
        self.sha.update(line.encode("utf-8"))
        self.count += 1
        if self.fh:
            self.fh.write(line)

    def close(self) -> dict:
        if self.fh:
            self.fh.close()
            self.fh = None
        return {"records": self.count, "sha256": self.sha.hexdigest()}


class TextWriter(JsonlWriter):
    def write(self, line: str) -> None:            # type: ignore[override]
        data = line if line.endswith("\n") else line + "\n"
        self.sha.update(data.encode("utf-8"))
        self.count += 1
        if self.fh:
            self.fh.write(data)


class NullWriter(JsonlWriter):
    def __init__(self):
        super().__init__(None)
        self.records: list = []
        self.keep = False

    def write(self, obj) -> None:
        super().write(obj)
        if self.keep:
            self.records.append(obj)


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =========================================================================== dataset export
ID_COLUMNS = ["run_id", "scenario_id", "param_group", "split", "t_sim_s", "timestamp_utc", "scenario_domain"]
SENSOR_ONLY = (["record_status", "voltage_quality", "current_quality", "pack_current_a"]
               + [f"cell_voltage_v_{i}" for i in range(1, 5)] + [f"cumulative_tap_voltage_v_{i}" for i in range(1, 5)]
               + [f"cell_temperature_c_{i}" for i in range(1, 5)] + [f"temperature_quality_{i}" for i in range(1, 5)]
               + [f"nano_adc_tap_raw_{i}" for i in range(1, 5)] + [f"nano_adc_ntc_raw_{i}" for i in range(1, 5)])
CONTROL = (["charge_commanded", "discharge_commanded", "pack_relay_commanded", "esr_command_mask", "leak_command_mask",
            "controller_state", "trip_reason"] + [f"heater_pwm_command_{i}" for i in range(1, 5)])
FEATURE_SETS = {"sensor_only": SENSOR_ONLY, "sensor_plus_control": SENSOR_ONLY + CONTROL}
TARGETS = (["target_class", "target_esr_mask", "target_leak_mask", "target_heat_mask", "target_sensor_fault",
            "target_transport_fault", "target_i2c_fault", "label_ambiguous", "target_i_pack_true_a"]
           + [f"target_v_cap_internal_v_{i}" for i in range(1, 5)] + [f"target_cell_temp_true_c_{i}" for i in range(1, 5)])
# Never usable as features in any feature set (labels / modeled fault state / truth)
NEVER_FEATURES = {"fault_requested", "fault_modeled_applied", "fault_commanded", "fault_physical_observed",
                  "fault_request_last_ended", "power_requested", "truth.*", "target_*"}
# Additionally excluded from sensor_only (they reveal the injected fault / operating command)
CONTROL_COLUMNS = set(CONTROL)
DATASET_CONFIGS = ("balanced_training", "deployment_like_prevalence")


def _flatten_obs(r: dict) -> dict:
    row = {k: r.get(k) for k in ("record_status", "voltage_quality", "current_quality", "pack_current_a",
                                 "charge_commanded", "discharge_commanded", "pack_relay_commanded",
                                 "esr_command_mask", "leak_command_mask", "controller_state", "trip_reason",
                                 "t_sim_s", "timestamp_utc", "run_id", "scenario_id")}
    for name in ("cell_voltage_v", "cumulative_tap_voltage_v", "cell_temperature_c", "temperature_quality",
                 "nano_adc_tap_raw", "nano_adc_ntc_raw", "heater_pwm_command"):
        for i, v in enumerate(r[name], 1):
            row[f"{name}_{i}"] = v
    return row


def _targets(t: dict | None) -> dict:
    if t is None:
        return {k: None for k in TARGETS}
    row = {k: t[k] for k in ("target_class", "target_esr_mask", "target_leak_mask", "target_heat_mask",
                             "target_sensor_fault", "target_transport_fault", "target_i2c_fault", "label_ambiguous")}
    row["target_i_pack_true_a"] = t["i_pack_true_a"]
    for i in range(4):
        row[f"target_v_cap_internal_v_{i + 1}"] = t["v_cap_internal_v"][i]
        row[f"target_cell_temp_true_c_{i + 1}"] = t["cell_temp_true_c"][i]
    return row


def _u(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def _joined_rows(run_dir: Path):
    """Observation rows joined (nearest, |dt| <= 0.5 s, causal two-pointer merge) with truth targets."""
    truth = read_jsonl(run_dir / "truth.jsonl")
    cur = next(truth, None)
    nxt = next(truth, None)
    for r in read_jsonl(run_dir / "observations.jsonl"):
        t = r["t_sim_s"]
        while nxt is not None and abs(nxt["t_sim_s"] - t) <= abs(cur["t_sim_s"] - t):
            cur, nxt = nxt, next(truth, None)
        match = cur if cur is not None and abs(cur["t_sim_s"] - t) <= 0.5 else None
        yield _flatten_obs(r), _targets(match)


def assign_splits(manifests: list[dict], split_by: str, fractions: dict) -> dict:
    out = {}
    for m in manifests:
        if m["split"] != "in_distribution":
            out[m["run_id"]] = m["split"]
            continue
        key = m["run_id"] if split_by == "run_id" else m["seeds"]["param_group"]
        u = _u("split", key)
        out[m["run_id"]] = ("train" if u < fractions["train"] else
                            "val" if u < fractions["train"] + fractions["val"] else "test")
    return out


def export_dataset(path: Path, fmt: str = "csv", split_by: str = "run_id", out: Path | None = None,
                   include_boundary: bool = False, deployment_normal_share: float | None = None,
                   fractions: dict | None = None, log=print) -> dict:
    from .validation import find_runs
    path = Path(path)
    out = Path(out) if out else path / "export"
    if split_by not in ("run_id", "param_group"):
        raise ValueError("--split-by must be run_id or param_group")
    if fmt not in ("csv", "parquet"):
        raise ValueError("--format must be csv or parquet")
    parquet = None
    if fmt == "parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            parquet = (pa, pq)
        except ImportError:
            log("[cg-sim] pyarrow not installed: Parquet skipped, writing CSV instead")
            fmt = "csv"
    manifests, excluded = [], []
    for rd in find_runs(path):
        m = json.loads((rd / "manifest.json").read_text())
        if m["status"] != "complete":
            excluded.append({"run_id": m["run_id"], "reason": "incomplete"})
        elif m["scenario_domain"] == "simulation_only_boundary" and not include_boundary:
            excluded.append({"run_id": m["run_id"], "reason": "simulation_only_boundary excluded by default"})
        else:
            m["_dir"] = rd
            manifests.append(m)
    opts = manifests[0].get("dataset_options", {}) if manifests else {}
    fractions = fractions or opts.get("split_fractions") or {"train": 0.7, "val": 0.15, "test": 0.15}
    if deployment_normal_share is None:
        deployment_normal_share = float(opts.get("deployment_normal_share", 0.95))
    splits = assign_splits(manifests, split_by, fractions)
    # pass 1: class counts per split
    counts: dict = {}
    for m in manifests:
        for _, t in _joined_rows(m["_dir"]):
            c = counts.setdefault(splits[m["run_id"]], {})
            cls = t["target_class"] or "unlabelled"
            c[cls] = c.get(cls, 0) + 1
    keep = {}
    for sp, c in counts.items():
        labelled = {k: v for k, v in c.items() if k != "unlabelled"}
        mn = min(labelled.values()) if labelled else 0
        bal = {k: (mn / v if v else 0.0) for k, v in labelled.items()}
        n_norm = labelled.get("normal", 0)
        n_fault = sum(v for k, v in labelled.items() if k != "normal")
        p = deployment_normal_share
        if n_norm and n_fault:
            nat = n_norm / (n_norm + n_fault)
            k_fault = min(1.0, n_norm * (1 - p) / p / n_fault) if nat < p else 1.0
            k_norm = min(1.0, n_fault * p / (1 - p) / n_norm) if nat > p else 1.0
        else:
            k_fault = k_norm = 1.0
        dep = {k: (k_norm if k == "normal" else k_fault) for k in labelled}
        keep[sp] = {"balanced_training": bal, "deployment_like_prevalence": dep}
    # pass 2: write
    files, writers, ratios = {}, {}, {}
    out.mkdir(parents=True, exist_ok=True)
    cols = {fs: ID_COLUMNS + feats + TARGETS + ["in_balanced_training", "in_deployment_like_prevalence"]
            for fs, feats in FEATURE_SETS.items()}
    buffers: dict = {}
    for m in manifests:
        sp = splits[m["run_id"]]
        for obs, tgt in _joined_rows(m["_dir"]):
            cls = tgt["target_class"]
            u = _u("select", m["run_id"], obs["t_sim_s"])
            sel = {dc: bool(cls is not None and u < keep[sp][dc].get(cls, 0.0)) for dc in DATASET_CONFIGS}
            for dc in DATASET_CONFIGS:
                if sel[dc]:
                    r = ratios.setdefault(dc, {}).setdefault(sp, {})
                    r[cls] = r.get(cls, 0) + 1
            row = dict(obs, **tgt, param_group=m["seeds"]["param_group"], split=sp,
                       scenario_domain=m["scenario_domain"], in_balanced_training=sel["balanced_training"],
                       in_deployment_like_prevalence=sel["deployment_like_prevalence"])
            for fs in FEATURE_SETS:
                key = (fs, sp)
                vals = [row.get(c) for c in cols[fs]]
                if fmt == "csv":
                    if key not in writers:
                        p = out / fs / f"{sp}.csv"
                        p.parent.mkdir(parents=True, exist_ok=True)
                        fh = open(p, "w", newline="", encoding="utf-8")
                        w = csv.writer(fh)
                        w.writerow(cols[fs])
                        writers[key] = (fh, w)
                        files[f"{fs}/{sp}.csv"] = 0
                    writers[key][1].writerow(["" if v is None else v for v in vals])
                    files[f"{fs}/{sp}.csv"] += 1
                else:
                    buffers.setdefault(key, []).append(vals)
                    if len(buffers[key]) >= 10000:
                        _flush_parquet(parquet, out, key, cols[key[0]], buffers, writers, files)
    for key in list(buffers):
        _flush_parquet(parquet, out, key, cols[key[0]], buffers, writers, files)
    for fh_w in writers.values():
        fh_w[0].close()
    man = {"schema_version": "cg_sim_export_manifest_v1", "source": "synthetic", "format": fmt,
           "split_by": split_by, "split_fractions": fractions,
           "splits": {sp: sorted(r for r, s in splits.items() if s == sp) for sp in sorted(set(splits.values()))},
           "excluded_runs": excluded, "feature_sets": FEATURE_SETS, "targets": TARGETS,
           "never_features": sorted(NEVER_FEATURES), "sensor_only_excludes": sorted(CONTROL_COLUMNS),
           "leakage_guard": ("sensor_only excludes commanded fault/charge state; targets come from truth.jsonl and are "
                             "prefixed target_; groups never cross splits"),
           "class_counts_natural": counts, "dataset_configs": {
               "balanced_training": {"description": "sample-level downsampling to the rarest class per split",
                                     "class_counts": ratios.get("balanced_training", {})},
               "deployment_like_prevalence": {"description": f"normal share {deployment_normal_share}",
                                              "class_counts": ratios.get("deployment_like_prevalence", {})}},
           "files": files,
           "notice": "synthetic data; metrics on it are synthetic validation, not measured performance"}
    (out / "export_manifest.json").write_text(json.dumps(man, indent=2))
    return man


def _flush_parquet(parquet, out: Path, key, cols, buffers, writers, files):
    pa, pq = parquet
    rows = buffers.pop(key, [])
    if not rows:
        return
    table = pa.table({c: [r[i] for r in rows] for i, c in enumerate(cols)})
    if key not in writers:
        p = out / key[0] / f"{key[1]}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        w = pq.ParquetWriter(str(p), table.schema)
        writers[key] = (w, None)
        files[f"{key[0]}/{key[1]}.parquet"] = 0
    try:
        writers[key][0].write_table(table.cast(writers[key][0].schema))
    except (pa.ArrowInvalid, pa.ArrowTypeError, ValueError):
        writers[key][0].write_table(table)
    files[f"{key[0]}/{key[1]}.parquet"] += len(rows)
