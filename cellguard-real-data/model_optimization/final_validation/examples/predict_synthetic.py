"""Synthetic interface check. The printed numbers are not measured-data scores."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integration"))

from classifier_adapter import ClassifierAdapter
from residual_adapter import ResidualAdapter
from rul_adapter import RulAdapter

cycle = np.linspace(100, 4000, 80)
cap = 1.0 - 0.00004 * (cycle - cycle[0])
esr = 0.02 + 0.0000002 * (cycle - cycle[0])
rul = RulAdapter().predict(cycle, cap, esr)
print("rul_schema", rul["schema"])
print("rul_cycles", rul["rul_cycles"])
print("interval_95_conformal", rul["interval_95_conformal"])
print("gpr_std", rul["gpr_std"])

classifier = ClassifierAdapter().predict(np.linspace(0.2, 1.0, 44).reshape(1, -1))
print("classifier_schema", classifier["schema"])
print("classifier_label", classifier["label"][0])

voltage = ResidualAdapter().predict_voltage(np.array([2.5, 2.5, 2.5, 2.5, 25, 25, 25, 25, 0.01, 0, 0, 0, 0, 1.0]))
print("voltage_shape", tuple(voltage.shape))
