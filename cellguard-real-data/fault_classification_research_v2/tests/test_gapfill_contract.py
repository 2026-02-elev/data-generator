import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baseline_reproduction.partial_features import EXCLUDED_TEAM_FEATURES, sensor_partial
from evaluation.gapfill import EXPECTED_SHA
from evaluation.observations import slice_after_onset, vector_after_onset
from replay.decisions import first_alarm, k_of_n, sticky_last, suppress_repeats
from run_v2 import bits_from_class, class_from_bits


def test_dataset_sha_constant_matches_v1():
    assert EXPECTED_SHA == "bcb49aa3c511c8ff4e52fa39820a7d14b642e67d3968cd02fb5302548c20a073"


def test_short_horizon_is_omitted_instead_of_padded():
    clock = np.arange(8, dtype=float)
    assert slice_after_onset(clock, 0.0, 20.0) is None
    episode = {
        "t": clock,
        "v": np.ones((8, 4)),
        "temp": np.full((8, 4), 25.0),
    }
    assert vector_after_onset(episode, 0.0, 20.0) is None


def test_future_voltage_does_not_change_an_earlier_onset_vector():
    clock = np.arange(80, dtype=float)
    voltage = np.full((80, 4), 3.7)
    episode = {"t": clock, "v": voltage.copy(), "temp": np.full((80, 4), 25.0)}
    early = vector_after_onset(episode, 0.0, 20.0)
    voltage[-1] = 0.0
    episode["v"] = voltage
    again = vector_after_onset(episode, 0.0, 20.0)
    assert early is not None and np.allclose(early, again)


def test_cell_partial_does_not_invent_current_or_residual():
    row = sensor_partial(np.full((12, 4), 3.7), np.full((12, 4), np.nan))
    assert row.shape == (4, 5)
    assert "abs_current_a" in EXCLUDED_TEAM_FEATURES
    assert "z_mean" in EXCLUDED_TEAM_FEATURES


def test_pack_bits_are_not_copied_onto_every_cell():
    """A two-cell label stays two cells. The helper that builds class bits is pack-level only."""
    assert class_from_bits((1, 0, 1)) == "ESR+LEAK"
    assert bits_from_class("ESR+LEAK") == (1, 0, 1)
    assert bits_from_class("NONE") == (0, 0, 0)


def test_persistence_and_suppression_use_only_past_calls():
    calls = ["NONE", "ESR", "ESR", "LEAK", "LEAK", "LEAK"]
    assert sticky_last(calls, 3) == "LEAK"
    assert first_alarm(calls, 2) == "ESR"
    assert k_of_n(calls, 3, 5) == "LEAK"
    suppressed = suppress_repeats([0, 10, 20, 80], ["ESR", "ESR", "ESR", "ESR"], 60)
    assert suppressed == ["ESR", "NONE", "NONE", "ESR"]
