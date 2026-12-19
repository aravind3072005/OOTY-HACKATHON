"""Small tests cover the shared schema and deterministic splits."""
import numpy as np
import pandas as pd
from src.common.schema import validate_manifest, validate_predictions
from src.common.splits import make_splits
from src.common.taxonomy import inherit_nearest_lineage
from src.openset import OpenSetModel


def test_split_is_deterministic():
    labels = [f"bird_{i % 8:02d}" for i in range(100)] + ["noise"] * 20
    a = make_splits(labels, seed=42)
    b = make_splits(labels, seed=42)
    assert a == b
    assert set(a.values()) <= {
        "train", "val_known", "test_known", "val_unknown", "test_unknown"
    }


def test_manifest_and_prediction_schema():
    manifest = pd.DataFrame([{
        "obs_id": "a_000001", "modality": "audio", "path": "x.wav",
        "label": None, "split": None, "site": None, "recorder_id": None,
        "timestamp": None, "habitat": None, "event_id": None, "quality": 0.5,
    }])
    validate_manifest(manifest)
    pred = pd.DataFrame([{
        "obs_id": "a_000001", "modality": "audio", "verdict": "known",
        "confidence": 0.8, "top1_species": "bird", "top1_prob": 0.8,
        "topk": "[]", "novelty_score": 0.2, "score_components": "{}",
        "noise_prob": 0.1, "quality": 0.5, "nearest_species": "bird",
        "nearest_dist": 0.2, "lineage": "{}", "lineage_match_level": "species",
        "explanation": "This is a known bird.",
    }])
    validate_predictions(pred)


def test_openset_decide_priority():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(30, 8)).astype(np.float32)
    labels = np.array([f"bird_{i % 3}" for i in range(30)])
    val_known = rng.normal(size=(12, 8)).astype(np.float32)
    val_unknown = rng.normal(3, size=(12, 8)).astype(np.float32)
    model = OpenSetModel(k_neighbors=3).fit(train, labels, val_known, val_unknown)
    verdict = model.decide(val_known, np.zeros(len(val_known)), np.ones(len(val_known)))
    assert set(verdict).issubset({"known", "possible_novel", "noise", "ambiguous"})
    assert model.decide(
        val_known[:1], np.ones(1), np.ones(1)
    )[0] == "noise"
    assert model.decide(
        val_known[:1], np.zeros(1), np.zeros(1)
    )[0] == "ambiguous"


def test_openset_score_is_independent_of_batch_composition():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(30, 8)).astype(np.float32)
    labels = np.array([f"bird_{i % 3}" for i in range(30)])
    known = rng.normal(size=(12, 8)).astype(np.float32)
    unknown = rng.normal(3, size=(12, 8)).astype(np.float32)
    model = OpenSetModel(k_neighbors=3).fit(train, labels, known, unknown)
    query = rng.normal(size=(1, 8)).astype(np.float32)
    batch = np.vstack([query, rng.normal(size=(20, 8)).astype(np.float32)])
    assert np.allclose(
        model.score(query)["combined"][0],
        model.score(batch)["combined"][0],
    )


def test_audio_lineage_is_inherited_from_nearest_species():
    lineage = inherit_nearest_lineage("Acridotheres tristis")
    assert lineage == {
        "class": "Aves", "order": None, "family": None,
        "genus": "Acridotheres",
    }
