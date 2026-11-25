import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.labels import EIGHT, FAULTS, bits_from_class, class_from_bits
from run_experiments import apply_thresholds, extra_fault_labels


def test_every_bit_pattern_maps_to_one_class():
    seen = set()
    for esr in (0, 1):
        for heat in (0, 1):
            for leak in (0, 1):
                name = class_from_bits((esr, heat, leak))
                seen.add(name)
                assert bits_from_class(name) == (esr, heat, leak)
    assert seen == set(EIGHT)


def test_threshold_order_is_esr_heat_leak():
    proba = np.array([[0.9, 0.1, 0.9]])
    assert apply_thresholds(proba, (0.5, 0.5, 0.5)) == ["ESR+LEAK"]
    assert FAULTS == ("ESR", "HEAT", "LEAK")


def test_none_false_alarm_counts_only_none_episodes():
    truth = ["NONE", "NONE", "ESR"]
    pred = ["ESR", "NONE", "NONE"]
    assert extra_fault_labels(truth, pred) == 1
    assert int(np.sum((np.array(truth) == "NONE") & (np.array(pred) != "NONE"))) == 1


def test_saved_models_reload_and_keep_width():
    scaler_a = joblib.load(ROOT / "models" / "experiment_a" / "best_model" / "preprocessing.joblib")
    model_a = joblib.load(ROOT / "models" / "experiment_a" / "best_model" / "model.joblib")
    pred_a = model_a.predict(scaler_a.transform(np.zeros((1, 32))))
    assert pred_a[0] in {"NONE", "ESR", "LEAK", "HEAT"}
    model_b = joblib.load(ROOT / "models" / "experiment_b" / "best_model" / "model.joblib")
    scaler_b = joblib.load(ROOT / "models" / "experiment_b" / "best_model" / "preprocessing.joblib")
    bits = model_b.predict(scaler_b.transform(np.zeros((1, 32))))
    assert bits.shape == (1, 3)
    manifest = json.loads((ROOT / "models" / "experiment_b" / "best_model" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["label_order"] == ["ESR", "HEAT", "LEAK"]
    banned = "One" + "Drive"
    assert banned not in json.dumps(manifest)
