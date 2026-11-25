"""Print schema facts needed for alignment. Does not write the data path."""
import gzip
import json
import sys
import zipfile
from collections import Counter

with zipfile.ZipFile(sys.argv[1]) as archive:
    name = next(n for n in archive.namelist() if n.endswith(".jsonl.gz"))
    counts = Counter()
    fault_keys = Counter()
    load_keys = Counter()
    nano = []
    dts = []
    prev_t = None
    shown_fault = False
    shown_load = False
    with archive.open(name) as raw, gzip.GzipFile(fileobj=raw) as gz:
        for line in gz:
            record = json.loads(line)
            kind = record.get("record_type")
            counts[kind] += 1
            if kind == "fault_event" and not shown_fault:
                print("fault_event keys", sorted(record.keys()))
                print("fault label keys", sorted((record.get("label") or {}).keys()))
                details = record.get("details") or {}
                print("fault details keys", sorted(details.keys())[:30])
                print("fault type fields", {k: record.get(k) for k in ("fault", "fault_type", "event")})
                shown_fault = True
            if kind == "loaded_sample" and not shown_load:
                details = record.get("details") or {}
                print("load details keys", sorted(details.keys()))
                print("nano", details.get("nano_ms"), "direction", details.get("direction"), "ts", record.get("timestamp_utc"))
                shown_load = True
            if kind == "telemetry" and counts[kind] <= 5:
                print("telemetry ts", record.get("timestamp_utc"), "phase", record.get("phase"))
            if kind == "loaded_sample" and len(nano) < 8:
                nano.append((record.get("details") or {}).get("nano_ms"))
            if kind == "telemetry" and counts["telemetry"] < 4000:
                ts = record.get("timestamp_utc")
                if prev_t and ts and ts >= prev_t:
                    # rough string compare is not a delta; skip
                    pass
                prev_t = ts
            if shown_fault and shown_load and counts["telemetry"] > 3 and counts["loaded_sample"] > 5:
                if counts["fault_event"] > 2 and counts["telemetry"] > 20:
                    break
    print("nano sample", nano)
    print("counts so far", dict(counts))
