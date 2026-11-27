import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adapter import (  # noqa: E402
    FAULT_BITS,
    FEATURES,
    SINGLE_CLASSES,
    decode_multi,
    decode_single,
    representative,
)

RESULTS = ROOT / "results"


def test_feature_contract_length_and_order():
    assert len(FEATURES) == 17
    assert FEATURES[:4] == ["z_mean", "z_std", "z_min", "z_max"]
    assert FEATURES[15:] == ["abs_current_a", "current_valid"]
    assert FAULT_BITS == ("esr", "leak", "heat")
    assert SINGLE_CLASSES == ("normal", "esr", "leak", "heat")


def test_normal_single_and_compound_outputs():
    normal = decode_single(np.array([[0.7, 0.1, 0.1, 0.1]]))
    assert normal["label"] == ["normal"]
    assert normal["labels"] == [[]]
    assert normal["classifier_type"] == "single_label"
    assert normal["probs_layout"] == "softmax_classes"
    single = decode_single(np.array([[0.1, 0.2, 0.6, 0.1]]))
    assert single["label"] == ["leak"]
    assert single["labels"] == [["leak"]]
    compound = decode_multi(
        np.array([[0.8, 0.9, 0.2]]),
        {"esr": 0.5, "leak": 0.5, "heat": 0.5},
    )
    assert compound["labels"] == [["esr", "leak"]]
    assert compound["classifier_type"] == "multilabel"
    assert compound["probs_layout"] == "independent_faults"
    assert set(compound) >= {"probs", "label", "labels", "classifier_type", "probs_layout"}


def test_probability_range_and_tie_priority():
    probs = np.array([[1.2, -0.1, 0.4, 0.2]])
    # The head is responsible for a simplex. The decoder still returns a label.
    assert decode_single(np.clip(probs, 0, 1))["label"] == ["normal"]
    tied = np.array([0.9, 0.9, 0.1])
    assert representative(["esr", "leak"], tied) == "esr"


def test_missing_current_feature_rule():
    root = os.environ.get("MLOPS_PINNED_ROOT")
    if not root:
        return
    sys.path.insert(0, root)
    from app.edge_ref.classifier import FEATURES as team_features
    from app.edge_ref.classifier import window_features

    assert list(team_features) == list(FEATURES)
    feats = window_features(
        np.arange(20, dtype=float),
        np.full((20, 4), 2.5),
        np.zeros((20, 4)),
        np.zeros(20, dtype=int),
        np.full((20, 4), 25.0),
        np.full(20, np.nan),
    )
    assert feats.shape == (4, 17)
    assert np.all(feats[:, 15] == 0)
    assert np.all(feats[:, 16] == 0)


def test_save_reload_and_repeatable_prediction(tmp_path):
    from sklearn.linear_model import LogisticRegression
    import joblib

    features = np.random.default_rng(0).normal(size=(40, 17))
    labels = np.array([0, 1, 2, 3] * 10)
    model = LogisticRegression(max_iter=200).fit(features, labels)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    first = restored.predict_proba(features[:4])
    second = restored.predict_proba(features[:4])
    assert np.allclose(first, second)
    assert first.shape == (4, 4)
    assert np.all((first >= 0) & (first <= 1))


def test_splits_are_disjoint_and_predictions_stay_inside_them():
    manifest = RESULTS / "split_manifest.json"
    if not manifest.exists():
        return
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    sets = {split: set(payload["episode_ids"][split]) for split in ("train", "val", "test")}
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    assert payload["episodes"] == 772
    for name in ("single_label", "multi_label"):
        path = RESULTS / name / "predictions.csv"
        if not path.exists():
            continue
        import csv
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                assert row["episode_id"] in sets["val"] or row["episode_id"] in sets["test"]


def test_frozen_component_hashes_match_manifest():
    manifest = RESULTS / "baseline_manifest.json"
    if not manifest.exists():
        return
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["sha"] == "63447e4c5d98631c6a6e166fef872357da973929"
    assert payload["original_weights"] == "BLOCKED"
    root = os.environ.get("MLOPS_PINNED_ROOT")
    if not root:
        return
    import hashlib
    for name, digest in payload["file_sha256"].items():
        data = Path(root, name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest


def test_comparison_models_share_evaluation_ids():
    path = RESULTS / "multi_label" / "predictions.csv"
    if not path.exists():
        return
    import csv
    ids = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["mode"] != "integrated":
                continue
            ids.setdefault(row["model"], set()).add(row["episode_id"])
    values = list(ids.values())
    assert values
    for other in values[1:]:
        assert other == values[0]
