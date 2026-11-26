import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.metrics import bits_from_class, class_from_bits
from replay.rules import first_stable, sticky_last


def test_compound_bits_do_not_reorder_faults():
    assert class_from_bits((1, 0, 1)) == "ESR+LEAK"
    assert bits_from_class("ESR+HEAT+LEAK") == (1, 1, 1)
    assert bits_from_class("NONE") == (0, 0, 0)


def test_persistence_uses_only_past_calls():
    calls = ["NONE", "ESR", "ESR", "LEAK", "LEAK", "LEAK"]
    assert sticky_last(calls, 3) == "LEAK"
    assert first_stable(calls, 2) == "ESR"


def test_future_window_does_not_change_an_earlier_slice():
    from data.cache import index_windows

    episode = {"t": [float(i) for i in range(40)]}
    first = [end for end, _start, _stop in index_windows(episode, 10, 1)]
    episode["t"][-1] = 1000.0
    second = [end for end, _start, _stop in index_windows(episode, 10, 1)]
    assert first
    assert all(left == right for left, right in zip(first, second) if left < 30)
