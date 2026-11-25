import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.features import NAMES, sequence, vector
from common.labels import EIGHT, FAULTS, bits_from_class, class_from_bits


def test_eight_class_bits_round_trip():
    for name in EIGHT:
        assert class_from_bits(bits_from_class(name)) == name
        assert len(bits_from_class(name)) == len(FAULTS)


def test_feature_names_do_not_include_commands():
    banned = ("fault_requested", "esr_mask", "episode_class", "pack_current", "stim_esr")
    for name in NAMES:
        for token in banned:
            assert token not in name


def test_sequence_does_not_grow_when_future_active_is_removed():
    episode = {
        "v": [[0.7, 0.7, 0.7, 0.7]] * 5 + [[0.6, 0.7, 0.7, 0.7]] * 10 + [[0.2, 0.7, 0.7, 0.7]] * 10,
        "temp": [[25, 25, 25, 25]] * 25,
        "stage": ["baseline"] * 5 + ["active"] * 10 + ["post"] * 10,
        "t": [f"2026-11-18T00:00:{index:02d}Z" for index in range(25)],
        "pulse_t": [],
        "pulse_mv": [],
    }
    causal = vector(episode, "causal_hold")
    episode["v"][-1] = [0.0, 0.0, 0.0, 0.0]
    again = vector(episode, "causal_hold")
    assert np.allclose(causal, again)
    long = {
        "v": [[0.7, 0.7, 0.7, 0.7]] * 5 + [[0.69, 0.7, 0.7, 0.7]] * 20 + [[0.1, 0.7, 0.7, 0.7]] * 20,
        "temp": [[25, 25, 25, 25]] * 45,
        "stage": ["baseline"] * 5 + ["active"] * 40,
        "t": [f"2026-11-18T00:00:{index:02d}Z" for index in range(45)],
        "pulse_t": [],
        "pulse_mv": [],
    }
    prefix = vector(long, "causal_prefix20")
    long["v"][-1] = [0.0, 0.0, 0.0, 0.0]
    assert np.allclose(prefix, vector(long, "causal_prefix20"))
    assert sequence(episode).shape == (20, 8)
