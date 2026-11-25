"""Train-only checks for protocol leakage. Does not fit a model or read the test labels into a selector."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.dataset import stream_episodes
from common.features import matrix
from common.labels import EIGHT

episodes, _ = stream_episodes(sys.argv[1])
rows = []
for eid, episode in episodes.items():
    rows.append(episode | {"id": eid})
rows.sort(key=lambda episode: episode["t"][0] if episode["t"] else "")
train = [row for row in rows if row["split"] == "train"]
features = matrix(train, "causal_hold")
# sag columns are indexes 6, 14, 22, 30
sag = features[:, [6, 14, 22, 30]]
by_class = defaultdict(list)
for row, sag_row in zip(train, sag):
    by_class[row["y"]].append(sag_row)
print("train sag")
for label in EIGHT:
    block = np.asarray(by_class[label])
    nonzero = np.any(np.abs(block) > 1e-6, axis=1).mean() if len(block) else None
    print(label, "n", len(block), "frac_nonzero_sag", None if nonzero is None else round(float(nonzero), 3),
          "mean_abs", None if not len(block) else round(float(np.mean(np.abs(block))), 3))
print("train time overlap")
for label in EIGHT:
    stamps = [row["t"][0] for row in train if row["y"] == label and row["t"]]
    print(label, min(stamps), max(stamps), "n", len(stamps))
print("train active length")
for label in EIGHT:
    lengths = [int(np.sum(np.asarray(row["stage"]) == "active")) for row in train if row["y"] == label]
    print(label, "mean_active", round(float(np.mean(lengths)), 2), "min", min(lengths), "max", max(lengths))
esr = next(row for row in train if row["y"] == "ESR")
stamps = esr["pulse_t"]
print("esr pulses", len(esr["pulse_mv"]), "stamp types", sorted({type(s).__name__ for s in stamps}))
print("first stamps", stamps[:3])
print("first mv", esr["pulse_mv"][:2], "last mv", esr["pulse_mv"][-1:])
print("shape mismatches")
for row in rows:
    expected = "none" if row["y"] == "NONE" else "single" if "+" not in row["y"] else "compound"
    if row["shape"] != expected:
        print(row["id"], row["split"], row["y"], row["shape"], row["fault_cells"])
