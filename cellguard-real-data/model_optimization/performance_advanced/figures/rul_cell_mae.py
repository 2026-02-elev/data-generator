"""Bar chart of this run's cell-level RUL MAE. Numbers come from saved JSON."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rul = ROOT / "results" / "rul"
gpr = json.loads((rul / "gpr_cell.json").read_text(encoding="utf-8"))["gpr"]["mae_cycles"]
challengers = json.loads((rul / "challengers.json").read_text(encoding="utf-8"))
names = ["gpr"] + [name for name, row in challengers.items() if "mae_cycles" in row]
values = [gpr] + [challengers[name]["mae_cycles"] for name in names[1:]]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(names, values, color="#4C78A8")
ax.set_ylabel("Cell MAE (cycles)")
ax.set_title("Ren cell-level cross-validation")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "rul_cell_mae.png", dpi=120)
print(ROOT / "figures" / "rul_cell_mae.png")
