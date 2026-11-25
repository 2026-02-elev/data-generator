import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "preprocessing"))
from features import landmark_features


def test_future_points_are_excluded_when_not_passed():
    cycle = np.linspace(100, 4000, 80)
    cap = 1.0 - 0.00004 * (cycle - cycle[0])
    esr = 0.02 * np.ones_like(cycle)
    changed = cap.copy()
    changed[70] = 0.2
    assert np.allclose(
        landmark_features(cycle[:60], cap[:60], esr[:60]),
        landmark_features(cycle[:60], changed[:60], esr[:60]),
    )
