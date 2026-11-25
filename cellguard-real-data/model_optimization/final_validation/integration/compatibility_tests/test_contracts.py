"""Interface checks. Synthetic rows verify the contract only; they are not measured-data scores."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from test_adapters import (  # noqa: F401
    test_classifier_probability_order,
    test_classifier_rejects_bad_input,
    test_features_do_not_read_points_left_out,
    test_missing_rul_file,
    test_ridge_cell_order_and_ewma_reset,
    test_rul_prediction_and_interval,
    test_rul_rejects_short_unsorted_and_nonfinite_history,
)
