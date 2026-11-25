import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integration"))
sys.path.insert(0, str(ROOT / "src"))

from classifier_adapter import ClassifierAdapter, ClassifierAdapterError
from features import landmark_features
from residual_adapter import EwmaState, ResidualAdapter, ResidualAdapterError
from rul_adapter import RulAdapter, RulAdapterError


def history(n=80, break_capacity=False):
    cycle = np.linspace(100, 4000, n)
    cap = 1.0 - 0.00004 * (cycle - cycle[0])
    esr = 0.02 + 0.0000002 * (cycle - cycle[0])
    if break_capacity:
        cap = cap.copy()
        cap[-1] = 0.2
    return cycle, cap, esr


def test_features_do_not_read_points_left_out():
    cycle, cap, esr = history()
    changed = cap.copy()
    changed[70] = 0.2
    assert np.allclose(landmark_features(cycle[:60], cap[:60], esr[:60]), landmark_features(cycle[:60], changed[:60], esr[:60]))


def test_rul_prediction_and_interval():
    model = RulAdapter()
    first = model.predict(*history())
    second = model.predict(*history())
    assert first["rul_cycles"] == second["rul_cycles"]
    low, high = first["interval_95_conformal"]
    assert first["rul_cycles"] >= 0
    assert low <= first["rul_cycles"] <= high
    assert first["gpr_std"] is None
    assert first["compatible_with_gpr_response"] is False
    assert len(first["feature_order"]) == 14


def test_rul_rejects_short_unsorted_and_nonfinite_history():
    model = RulAdapter()
    cycle, cap, esr = history(12)
    with pytest.raises(RulAdapterError):
        model.predict(cycle, cap, esr)
    cycle, cap, esr = history()
    with pytest.raises(RulAdapterError):
        model.predict(cycle[::-1], cap[::-1], esr[::-1])
    bad = cap.copy()
    bad[10] = np.nan
    with pytest.raises(RulAdapterError):
        model.predict(cycle, bad, esr)


def test_missing_rul_file(tmp_path):
    with pytest.raises(RulAdapterError):
        RulAdapter(model_path=tmp_path / "missing.joblib")


def test_classifier_probability_order():
    model = ClassifierAdapter()
    row = np.linspace(0.2, 1.0, 44)
    out = model.predict(row.reshape(1, -1))
    probs = np.asarray(out["probabilities"])
    assert probs.shape == (1, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert out["classes"] == ["NORMAL", "ESR", "LEAK", "HEAT"]
    assert out["label"][0] in out["classes"]
    assert out["compatible_with_edge_mlp"] is False
    again = model.predict(row.reshape(1, -1))
    assert again["probabilities"] == out["probabilities"]


def test_classifier_rejects_bad_input():
    model = ClassifierAdapter()
    with pytest.raises(ClassifierAdapterError):
        model.predict(np.ones((1, 17)))
    bad = np.ones((1, 44))
    bad[0, 0] = np.inf
    with pytest.raises(ClassifierAdapterError):
        model.predict(bad)


def test_ridge_cell_order_and_ewma_reset():
    model = ResidualAdapter()
    features = np.array([2.5, 2.5, 2.5, 2.5, 25, 25, 25, 25, 0.01, 0, 0, 0, 0, 1.0])
    predicted = model.predict_voltage(features)
    assert predicted.shape == (1, 4)
    residual = model.residual(features, predicted + 0.01)
    assert np.allclose(residual, 0.01)
    state = EwmaState()
    first = state.update(np.full(4, 0.01), 1.0, "run-a")
    second = state.update(np.zeros(4), 1.0, "run-a")
    reset = state.update(np.ones(4), 10.0, "run-a")
    switched = state.update(np.zeros(4), 1.0, "run-b")
    assert not np.allclose(first, second)
    assert np.allclose(reset, 1.0)
    assert np.allclose(switched, 0.0)
    with pytest.raises(ResidualAdapterError):
        model.predict_voltage(np.ones(13))
