"""Synthetic interface check. Printed values are not measured-data scores."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "inference"))
from predict import predict_fault, predict_rul, predict_voltage

cycle = np.linspace(100, 4000, 80)
cap = 1.0 - 0.00004 * (cycle - cycle[0])
esr = 0.02 + 0.0000002 * (cycle - cycle[0])
rul = predict_rul(cycle, cap, esr)
print("rul_cycles", rul["rul_cycles"])
print("interval_95_conformal", rul["interval_95_conformal"])
print("gpr_std", rul["gpr_std"])
print("fault_label", predict_fault(np.linspace(0.2, 1.0, 44))["label"])
print("voltage_shape", tuple(predict_voltage(np.array([2.5, 2.5, 2.5, 2.5, 25, 25, 25, 25, 0.01, 0, 0, 0, 0, 1.0])).shape))
