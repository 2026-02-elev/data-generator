import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_features.windows import NAMES, iter_windows, window_vector
from run_v2 import FAULTS, bits_from_class, class_from_bits


def _episode(n, gap=1.0):
    return {
        "t": [float(i * gap) for i in range(n)],
        "v": [[0.7, 0.7, 0.7, 0.7] for _ in range(n)],
        "temp": [[25.0, 25.0, 25.0, 25.0] for _ in range(n)],
        "stage": ["baseline"] * n,
    }


def test_feature_names_exclude_protocol_fields():
    banned = ("episode", "phase", "stim_", "mask", "command", "pack_current", "active_len")
    for name in NAMES:
        for token in banned:
            assert token not in name


def test_future_samples_do_not_change_an_earlier_window():
    episode = _episode(40)
    early = {t: vector.copy() for t, vector in iter_windows(episode, 10, 1)}
    episode["v"][-1] = [0.0, 0.0, 0.0, 0.0]
    again = {t: vector for t, vector in iter_windows(episode, 10, 1)}
    shared = [t for t in early if t < 30]
    assert shared
    for t in shared:
        assert np.allclose(early[t], again[t])


def test_gap_skips_the_window():
    episode = _episode(30)
    episode["t"][20] = episode["t"][19] + 10
    for index in range(21, 30):
        episode["t"][index] = episode["t"][20] + (index - 20)
    ends = [t for t, _vector in iter_windows(episode, 10, 1)]
    assert all(abs(t - episode["t"][20]) > 1 for t in ends if t > episode["t"][19])


def test_label_order_maps_team_order_explicitly():
    team = ("esr", "leak", "heat")
    ours = class_from_bits((1, 0, 1))
    assert ours == "ESR+LEAK"
    assert bits_from_class(ours) == (1, 0, 1)
    assert [fault.lower() for fault in FAULTS] != list(team)
    assert window_vector(
        np.arange(5, dtype=float),
        np.ones((5, 4)),
        np.full((5, 4), np.nan),
    ).shape == (32,)
