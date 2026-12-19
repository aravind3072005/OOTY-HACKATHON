import numpy as np
import pandas as pd

from src.common.splits import make_rotation_splits
from src.vision.rotation import evaluate_single_image_rotation


def test_single_image_rotation_returns_finite_metrics():
    rng = np.random.default_rng(7)
    labels = [f"species_{c}" for c in range(8) for _ in range(12)]
    manifest = pd.DataFrame({
        "obs_id": [f"v_{i:04d}" for i in range(len(labels))],
        "label": labels,
        "quality": np.ones(len(labels)),
        "noise_prob": np.zeros(len(labels)),
    })
    centers = rng.normal(size=(8, 16))
    emb = np.vstack([
        centers[c] + 0.1 * rng.normal(size=(12, 16)) for c in range(8)
    ]).astype(np.float32)

    rotations = make_rotation_splits(
        labels, k_unknown_test=2, val_unknown_count=2, repeats=1, seed=42
    )
    assert len(rotations) == 4
    result = evaluate_single_image_rotation(manifest, emb, rotations[0], seed=42)
    assert 0.0 <= result["novelty_auroc"] <= 1.0
    assert 0.0 <= result["unknown_recall_possible_novel"] <= 1.0
    assert 0.0 <= result["known_accuracy"] <= 1.0
    assert 0.0 <= result["open_set_f1"] <= 1.0
